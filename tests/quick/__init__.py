"""The device-free unit tier: ``python -m tests.quick``.

Every module here imports only numpy and the package's host halves, so the tier
runs on a machine with no Vulkan driver and finishes in seconds. It is the L1
rung of `docs/acceptance.md`: "can each kernel be tested on its own, in
seconds, without the model it belongs to?"

The tier exists because testability is granted by the architecture. A host
function welded to ``Device()`` cannot be tested without a card, and building a
card to check an index array is the equivalent of booting a game to read a
constant. The assertion that keeps it that way is
``test_import_invariant.test_host_modules_import_without_vulkan``.

No pytest: the repository has no test dependency and should not gain one. The
runner is :mod:`tests.quick._runner`.
"""
