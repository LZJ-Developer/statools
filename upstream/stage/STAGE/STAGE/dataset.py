import pandas as pd
import numpy as np
import torch
import scanpy as sc
import scipy.sparse as sp
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
import os

def get_data(
        adata,
        experiment='generation',
        sample_index=None,
        sample_barcode=None,
        sec_name='section',
        select_section=[1, 3, 5, 6, 8],
        path1='input_data',
):
    """ Get training data used to generation from original AnnData object

        Args:
            adata: AnnData object storing original data. Raw data should to be normalized. Highly variable genes should be identified.
            experiment: Different tasks. Available options are: "generation", "recovery" or "3d_model". Default is "generation".
            sample_index: Index of downsampled data. Available when experiment = "recovery".
            sample_barcode: Barcode of downsampled data. Available when experiment = "recovery".
            sec_name: Item in adata.obs.columns used for choosing training sections. Available when experiment = "3d_model".
            select_section: Index of training sections. Available when experiment = "3d_model".

        Return:
            used_gene: Highly variable genes used to generation from original AnnData object
            normed_data: Normalized data extracted from original AnnData object.
            adata_sample: Down-sampled AnnData object. Available when experiment = "recovery".
    """
    # PATCH (spatia tb-stage): pandas 2.x removed Series.nonzero(), which
    # scipy.sparse calls when a boolean Series is used as a column index.
    # Use an ndarray mask once; works whether or not the input is pre-subset.
    hvg = np.asarray(adata.var['highly_variable'], dtype=bool)
    used_gene = np.array(adata.var.index[hvg])

    if not os.path.isdir(path1):
        os.mkdir(path1)

    np.savetxt(path1+"/used_gene.txt", used_gene, fmt='%s')

    if experiment=='generation' or experiment=='higher_res':
        normed_data = sp.coo_matrix(adata.X[:, hvg].T).todense()
        normed_data = pd.DataFrame(normed_data)
        return used_gene, normed_data
    elif experiment=='recovery':
        adata_sample = adata[sample_barcode]
        normed_data = sp.coo_matrix(adata.X[sample_index][:, hvg].T).todense()
        # PATCH (spatia perf): normed_data.txt and normed_data_all.txt (273 MB
        # together, ~2.7 s of np.savetxt per run) were written here and read by
        # nothing in STAGE, the adapter or the audits. normed_data_all existed
        # only to be saved, so both the dump and its dead computation are gone;
        # the returned frame and every output below are unchanged.
        normed_data = pd.DataFrame(normed_data)
        return used_gene, normed_data, adata_sample
    elif experiment=='3d_model':
        normed_data = sp.coo_matrix(adata.X[adata.obs[sec_name].isin(select_section)][:, hvg].T).todense()
        normed_data = pd.DataFrame(normed_data)
        return used_gene, normed_data


class MyDataset(Dataset):
    """Operations with the datasets."""

    def __init__(self, normed_data, coor_df, transform=None):
        """
        Args:
            normed_data: Normalized data extracted from original AnnData object.
            coor_df: Spatial location extracted from original AnnData object.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        # PATCH (spatia perf): normed_data arrives as a genes x spots DataFrame.
        # `self.data.iloc[:, idx]` cost ~110 us per sample (354k calls in the
        # smoke run, 80% of the training loop). Convert once to a C-contiguous
        # spots x genes float32 array. The training loop cast every batch to
        # float32 anyway, so the tensors are bit-identical; the recovered matrix
        # hash is unchanged.
        self.data = np.array(normed_data.T, dtype=np.float32, order="C")
        self.label = np.asarray(coor_df, dtype=np.float32)
        self.transform = transform

    def __len__(self):
        return self.label.shape[0]

    def __getitem__(self, idx):
        sample = (self.data[idx], self.label[idx])
        if self.transform:
            sample = self.transform(sample)
        return sample


class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        data, label = sample[0], sample[1]

        return (torch.from_numpy(data), torch.from_numpy(label))


