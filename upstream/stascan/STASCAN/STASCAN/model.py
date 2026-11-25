"""Torch port of STASCAN's VGG16 classifier.

The rest of the package is unchanged: preparation.py still crops spots with
OpenCV and run_STASCAN.py still calls the three methods below. Only the model
module is replaced, because TensorFlow would put a second numpy/CUDA stack in
the tool interpreter.

Two decisions are recorded here because they change results.

weights
    torchvision's ``IMAGENET1K_V1`` is *not* the Caffe checkpoint Keras ships:
    its own metadata says "trained from scratch by using a simplified training
    recipe". Mapping the Keras no-top file onto it gives a max absolute
    difference of 1.80 (block1_conv1) with correlation ~0, so using it would
    have started the port from different features. The default therefore loads
    the exact Keras file the upstream code loads, maps
    (kh, kw, in, out) -> (out, in, kh, kw) without reversing channels (upstream
    feeds raw RGB and never calls preprocess_input), and refuses to run when
    the file is absent instead of silently substituting torchvision weights.

preprocess
    ``raw``   faithful: RGB scaled to [0, 1], no mean subtraction. This is what
              upstream feeds a Caffe-derived network.
    ``caffe`` the preprocessing those weights expect: RGB -> BGR and subtract
              [103.939, 116.779, 123.68] after scaling to [0, 255].

augmentation
    Keras ImageDataGenerator with fill_mode='nearest'. torchvision's
    RandomAffine can only fill with a constant, so the affine is applied with
    ``grid_sample(padding_mode="border")``, which replicates edge pixels.
"""
import glob
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import VGG16_Weights, vgg16

CONV_INDEX = [0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28]
IMAGENET_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)
WEIGHTS_URL = ("https://storage.googleapis.com/tensorflow/keras-applications/"
               "vgg16/vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5")


def weights_path(explicit=None):
    path = (explicit or os.environ.get("SPATIA_STASCAN_VGG16_WEIGHTS")
            or os.environ.get("STASCAN_VGG16_WEIGHTS"))
    if not path:
        raise FileNotFoundError(
            "missing_vgg16_weights: set SPATIA_STASCAN_VGG16_WEIGHTS to the "
            f"Keras VGG16 no-top file ({WEIGHTS_URL}). torchvision's "
            "IMAGENET1K_V1 is a different checkpoint and is not substituted.")
    return path


def keras_vgg16_features(path):
    """torchvision VGG16 features carrying the exact Keras conv kernels."""
    import h5py

    kernels, biases = {}, {}
    with h5py.File(path, "r") as fh:
        def collect(name, obj):
            if not isinstance(obj, h5py.Dataset):
                return
            layer = name.split("/")[0]
            if obj.ndim == 4:
                kernels[layer] = np.asarray(obj, dtype=np.float32)
            elif obj.ndim == 1:
                biases[layer] = np.asarray(obj, dtype=np.float32)
        fh.visititems(collect)
    if len(kernels) != len(CONV_INDEX):
        raise ValueError(f"{path}: {len(kernels)} conv kernels, expected 13")

    base = vgg16(weights=None).features
    state = base.state_dict()
    for (layer, kernel), idx in zip(kernels.items(), CONV_INDEX):
        target = state[f"{idx}.weight"]
        if tuple(target.shape) != (kernel.shape[3], kernel.shape[2],
                                   kernel.shape[0], kernel.shape[1]):
            raise ValueError(f"{layer}: shape {kernel.shape} does not map to {idx}")
        # Keras (kh, kw, in, out) -> torch (out, in, kh, kw); no channel flip,
        # because upstream feeds the network RGB, not the BGR it was trained on.
        state[f"{idx}.weight"] = torch.from_numpy(
            np.transpose(kernel, (3, 2, 0, 1)).copy())
        state[f"{idx}.bias"] = torch.from_numpy(biases[layer].copy())
    base.load_state_dict(state)
    return base


class STASCANNet(nn.Module):
    def __init__(self, n_class, features):
        super().__init__()
        self.features = features
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, n_class),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def preprocess_batch(x, mode):
    """x is float32 in [0, 1], NCHW, RGB."""
    if mode == "raw":
        return x
    if mode == "caffe":
        x = (x[:, [2, 1, 0]] * 255.0) - torch.from_numpy(
            IMAGENET_MEAN).view(1, 3, 1, 1).to(x.device)
        return x
    raise ValueError(f"unknown preprocess mode: {mode}")


def _affine_matrix(degrees, translate, scale, shear, width, height):
    """Inverse affine (output pixel -> input pixel), PIL/Keras conventions."""
    angle = np.deg2rad(random.uniform(-degrees, degrees))
    shear_x = np.deg2rad(random.uniform(-shear, shear))
    zoom = random.uniform(*scale)
    tx = random.uniform(-translate[0], translate[0]) * width
    ty = random.uniform(-translate[1], translate[1]) * height
    cx, cy = width / 2.0 - 0.5, height / 2.0 - 0.5

    def mat2(a, b, c, d, e, f):
        return np.array([[a, b, e], [c, d, f], [0.0, 0.0, 1.0]])

    # Keras order: T(tx,ty) . T(c) . S(zoom) . Sh(shear) . R(angle) . T(-c),
    # with Keras' own shear and rotation matrices.
    forward = (mat2(1, 0, 0, 1, tx, ty)
               @ mat2(1, 0, 0, 1, cx, cy)
               @ mat2(zoom, 0, 0, zoom, 0, 0)
               @ mat2(1, -np.sin(shear_x), 0, np.cos(shear_x), 0, 0)
               @ mat2(np.cos(angle), -np.sin(angle),
                      np.sin(angle), np.cos(angle), 0, 0)
               @ mat2(1, 0, 0, 1, -cx, -cy))
    return np.linalg.inv(forward)


def random_affine(image, degrees=40, translate=(0.2, 0.2), scale=(0.8, 1.2),
                  shear=20):
    _, height, width = image.shape
    inv = _affine_matrix(degrees, translate, scale, shear, width, height)
    # Normalised-coordinate form for affine_grid (align_corners=False).
    n = np.array([[2.0 / width, 0, -(width - 1.0) / width],
                  [0, 2.0 / height, -(height - 1.0) / height],
                  [0, 0, 1.0]])
    n_inv = np.array([[width / 2.0, 0, (width - 1.0) / 2.0],
                      [0, height / 2.0, (height - 1.0) / 2.0],
                      [0, 0, 1.0]])
    theta = torch.from_numpy((n @ inv @ n_inv)[:2]).float().unsqueeze(0)
    grid = F.affine_grid(theta, (1,) + tuple(image.shape), align_corners=False)
    out = F.grid_sample(image.unsqueeze(0), grid, mode="nearest",
                        padding_mode="border", align_corners=False)
    return out.squeeze(0)


class _SpotDataset(torch.utils.data.Dataset):
    def __init__(self, root, classes, train, preprocess):
        self.items = []
        for index, name in enumerate(classes):
            folder = os.path.join(root, name)
            for path in sorted(glob.glob(os.path.join(folder, "*.png"))):
                self.items.append((path, index))
        if not self.items:
            raise RuntimeError(f"no training images under {root}")
        self.train = train
        self.preprocess = preprocess

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        image = Image.open(path).convert("RGB")
        # Keras flow_from_directory resizes with PIL's default (nearest).
        image = image.resize((224, 224), Image.NEAREST)
        x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy())
        x = x.permute(2, 0, 1)
        if self.train:
            x = random_affine(x)
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
        x = x / 255.0
        x = preprocess_batch(x.unsqueeze(0), self.preprocess).squeeze(0)
        return x, label


class BuildModel():

    def __init__(self, n_class=None, pretrained=None, weights=None,
                 preprocess=None, seed=None, device=None):
        self.name = "BuildModel"
        self.batch_size = 32
        self.n_class = n_class
        # The adapter sets these before the package's no-argument BuildModel()
        # call site runs; explicit arguments still win.
        self.pretrained = pretrained or os.environ.get(
            "SPATIA_STASCAN_PRETRAINED", "keras_caffe")
        self.weights = weights
        self.preprocess = preprocess or os.environ.get(
            "SPATIA_STASCAN_PREPROCESS", "raw")
        self.seed = int(seed if seed is not None
                        else os.environ.get("SPATIA_STASCAN_SEED", 1234))
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    def _model(self, n_class):
        torch.manual_seed(self.seed)
        if self.pretrained == "keras_caffe":
            features = keras_vgg16_features(weights_path(self.weights))
        elif self.pretrained == "torchvision":
            features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        elif self.pretrained in (None, "none"):
            features = vgg16(weights=None).features
        else:
            raise ValueError(f"unknown pretrained setting: {self.pretrained}")
        return STASCANNet(n_class, features).to(self.device)

    def _classes(self, traindata_path):
        classes = sorted(
            name for name in os.listdir(traindata_path)
            if os.path.isdir(os.path.join(traindata_path, name)))
        if self.n_class is not None and len(classes) != self.n_class:
            raise RuntimeError(
                f"{len(classes)} class folders, n_class={self.n_class}")
        return classes

    def _loaders(self, classes, traindata_path, testdata_path=None):
        train = _SpotDataset(traindata_path, classes, True, self.preprocess)
        train_loader = torch.utils.data.DataLoader(
            train, batch_size=self.batch_size, shuffle=True, num_workers=4,
            pin_memory=self.device.startswith("cuda"), drop_last=False)
        test_loader = None
        if testdata_path is not None:
            test = _SpotDataset(testdata_path, classes, False, self.preprocess)
            test_loader = torch.utils.data.DataLoader(
                test, batch_size=self.batch_size, shuffle=False, num_workers=4,
                pin_memory=self.device.startswith("cuda"))
        return train_loader, test_loader

    def _fit(self, model, train_loader, test_loader, lr, epochs, log_path,
             model_path, classes):
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9)
        criterion = nn.CrossEntropyLoss()
        history = {"loss": [], "val_loss": [], "accuracy": [],
                   "val_accuracy": []}
        # The one numeric change in this port: the forward pass runs in BF16.
        # Keras trained it in FP32; at the 224x224 input the port actually uses
        # (40x40 crops resized up), a VGG16 step measured 50.6 ms in FP32 and
        # 30.1 ms under autocast on a 5090, and an epoch here is almost nothing
        # but that step. FP32 already gets TF32 through cuDNN, so this is the
        # only precision lever left. Backward stays outside the context, which
        # is what autocast expects; a CPU run disables it.
        autocast = torch.autocast("cuda", dtype=torch.bfloat16,
                                  enabled=torch.cuda.is_available())

        for epoch in range(epochs):
            model.train()
            total, correct, loss_sum = 0, 0, 0.0
            for images, labels in train_loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with autocast:
                    logits = model(images)
                    loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(labels)
                correct += int((logits.argmax(1) == labels).sum())
                total += len(labels)
            history["loss"].append(loss_sum / max(total, 1))
            history["accuracy"].append(correct / max(total, 1))

            if test_loader is not None:
                model.eval()
                v_total, v_correct, v_loss = 0, 0, 0.0
                with torch.no_grad():
                    for images, labels in test_loader:
                        images = images.to(self.device, non_blocking=True)
                        labels = labels.to(self.device, non_blocking=True)
                        with autocast:
                            logits = model(images)
                            loss = criterion(logits, labels)
                        v_loss += loss.item() * len(labels)
                        v_correct += int((logits.argmax(1) == labels).sum())
                        v_total += len(labels)
                history["val_loss"].append(v_loss / max(v_total, 1))
                history["val_accuracy"].append(v_correct / max(v_total, 1))
            else:
                history["val_loss"].append(float("nan"))
                history["val_accuracy"].append(float("nan"))
            print(f"epoch {epoch + 1}/{epochs} loss={history['loss'][-1]:.4f} "
                  f"acc={history['accuracy'][-1]:.4f} "
                  f"val_loss={history['val_loss'][-1]:.4f} "
                  f"val_acc={history['val_accuracy'][-1]:.4f}", flush=True)

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save({
            "state_dict": model.state_dict(),
            "classes": classes,
            "n_class": len(classes),
            "preprocess": self.preprocess,
            "pretrained": self.pretrained,
            "weights_path": self.weights if self.pretrained == "keras_caffe" else None,
            "arch": "vgg16",
        }, model_path)
        # Upstream's four-row log; StatPlot.Loss_Accuracy_Curve reads it.
        np.savetxt(log_path, [history["loss"], history["val_loss"],
                              history["accuracy"], history["val_accuracy"]],
                   fmt="%s", delimiter="\t")
        return history

    def base_model(self, traindata_path, testdata_path, output_path, n_class,
                   lr=1e-3, epochs=50, model_name="base_model.pt"):
        classes = self._classes(traindata_path)
        model = self._model(n_class)
        train_loader, test_loader = self._loaders(
            classes, traindata_path, testdata_path)
        history = self._fit(
            model, train_loader, test_loader, lr, epochs,
            os.path.join(output_path, "Models", "Log_BaseModel.txt"),
            os.path.join(output_path, "Models", model_name), classes)
        return {"n_class": n_class, "classes": classes,
                "n_train": len(train_loader.dataset), **history}

    def finetuned_model(self, basemodel, traindata_path, testdata_path,
                        output_path, lr=1e-4, epochs=50,
                        model_name="finetuned_model.pt"):
        checkpoint = torch.load(basemodel, map_location="cpu", weights_only=False)
        classes = checkpoint["classes"]
        model = self._model(checkpoint["n_class"])
        model.load_state_dict(checkpoint["state_dict"])
        train_loader, test_loader = self._loaders(
            classes, traindata_path, testdata_path)
        history = self._fit(
            model, train_loader, test_loader, lr, epochs,
            os.path.join(output_path, "Models", "Log_FinetunedModel.txt"),
            os.path.join(output_path, "Models", model_name), classes)
        return {"n_class": len(classes), "classes": classes,
                "n_train": len(train_loader.dataset), **history}

    def alltrain_model(self, traindata_path, output_path, n_class, lr=1e-3,
                       epochs=50, model_name="alltrain_model.pt"):
        classes = self._classes(traindata_path)
        model = self._model(n_class)
        train_loader, _ = self._loaders(classes, traindata_path)
        history = self._fit(
            model, train_loader, None, lr, epochs,
            os.path.join(output_path, "Models", "Log_AllTrainModel.txt"),
            os.path.join(output_path, "Models", model_name), classes)
        return {"n_class": n_class, "classes": classes,
                "n_train": len(train_loader.dataset), **history}


class BuildPrediction():

    def __init__(self, model, result_dir, device=None):
        self.name = "Prediction"
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model, map_location="cpu", weights_only=False)
        self.classes = checkpoint.get("classes")
        self.preprocess = checkpoint.get("preprocess", "raw")
        self.net = STASCANNet(checkpoint["n_class"],
                              vgg16(weights=None).features).to(self.device)
        self.net.load_state_dict(checkpoint["state_dict"])
        self.net.eval()
        self.result_dir = result_dir
        if not os.path.exists(result_dir + "/Predict/"):
            os.makedirs(result_dir + "/Predict/")

    def predict(self, image):
        img = Image.open(image).convert("RGB").resize((224, 224), Image.NEAREST)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32).copy())
        x = (x.permute(2, 0, 1) / 255.0).unsqueeze(0).to(self.device)
        x = preprocess_batch(x, self.preprocess)
        with torch.no_grad():
            probs = torch.softmax(self.net(x), dim=1).cpu().numpy()
        return probs, np.argmax(probs, axis=1)

    def prediction(self, input_spot, input_image, input_position,
                   predicting_type):
        celltype = list(set([x[-1] for x in input_spot]))
        celltype.sort()
        if self.classes is not None and list(celltype) != list(self.classes):
            raise RuntimeError(
                "checkpoint classes do not match the prior labels; a stale "
                f"model would mislabel spots: {self.classes} vs {celltype}")
        label = {i: celltype[i] for i in range(len(celltype))}
        print(label)

        imgsLib = glob.glob(os.path.join(input_image + "/", "*.png"))
        pre_type, pre_type_detail = [], []
        import itertools
        for each in imgsLib:
            pre_detail, pre = self.predict(each)
            imgname = each.split("/")[-1].split(".")[0]
            pre_type.append([imgname, int(pre), label[int(pre)]])
            pre_temp = list(itertools.chain.from_iterable(pre_detail.tolist()))
            pre_type_detail.append([imgname] + pre_temp)

        coor = {}
        with open(input_position) as f:
            for line in f.readlines():
                temp = line.split()
                coor[temp[2]] = [temp[0], temp[1]]

        filltype = []
        for each in pre_type:
            if each[0] in coor.keys():
                filltype.append(each + coor[each[0]])
        np.savetxt(self.result_dir + "/Predict/" + predicting_type +
                   "_predict.txt", filltype, fmt="%s", delimiter="\t")

        filltype_detail = []
        for each in pre_type_detail:
            if each[0] in coor.keys():
                filltype_detail.append(each + coor[each[0]])
        np.savetxt(self.result_dir + "/Predict/" + predicting_type +
                   "predict_detail.txt", filltype_detail, fmt="%s",
                   delimiter="\t")

    def prediction_dbit(self, input_spot, input_image, predicting_type):
        celltype = list(set([x[-1] for x in input_spot]))
        celltype.sort()
        label = {i: celltype[i] for i in range(len(celltype))}
        print(label)
        imgsLib = glob.glob(os.path.join(input_image + "/", "*.png"))
        pre_type, pre_type_detail = [], []
        import itertools
        for each in imgsLib:
            pre_detail, pre = self.predict(each)
            imgname = each.split("/")[-1].split(".")[0]
            pre_type.append([imgname, int(pre), label[int(pre)]])
            pre_temp = list(itertools.chain.from_iterable(pre_detail.tolist()))
            pre_type_detail.append([imgname] + pre_temp)
        np.savetxt(self.result_dir + "/Predict/" + predicting_type +
                   "_predict.txt", pre_type, fmt="%s", delimiter="\t")
        np.savetxt(self.result_dir + "/Predict/" + predicting_type +
                   "predict_detail.txt", pre_type_detail, fmt="%s",
                   delimiter="\t")
