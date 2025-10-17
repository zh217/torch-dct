import torch_dct
import scipy.fftpack as fftpack
import numpy as np
import torch

np.random.seed(1)

EPS = 1e-3

dst1 = lambda x: torch_dct.LinearDST(x.size(1), type="dst1")(x).data
idst1 = lambda x: torch_dct.LinearDST(x.size(1), type="idst1")(x).data


def dst(x, norm=None):
    return torch_dct.LinearDST(x.size(1), type="dst", norm=norm)(x).data


def idst(x, norm=None):
    return torch_dct.LinearDST(x.size(1), type="idst", norm=norm)(x).data


dst_2d = lambda x: torch_dct.apply_linear_2d(
    x, torch_dct.LinearDST(x.size(1), type="dst")
).data
dst_3d = lambda x: torch_dct.apply_linear_3d(
    x, torch_dct.LinearDST(x.size(1), type="dst")
).data
idst_2d = lambda x: torch_dct.apply_linear_2d(
    x, torch_dct.LinearDST(x.size(1), type="idst")
).data
idst_3d = lambda x: torch_dct.apply_linear_3d(
    x, torch_dct.LinearDST(x.size(1), type="idst")
).data


def test_dst1():
    for N in [2, 5, 32, 111]:
        x = np.random.normal(
            size=(
                1,
                N,
            )
        )
        ref = fftpack.dst(x, type=1)
        act = dst1(torch.tensor(x).float()).numpy()
        assert np.abs(ref - act).max() < EPS, ref

    for d in [2, 3, 4]:
        x = np.random.normal(size=(2,) * d)
        ref = fftpack.dst(x, type=1)
        act = dst1(torch.tensor(x).float()).numpy()
        assert np.abs(ref - act).max() < EPS, ref


def test_idst1():
    for N in [2, 5, 32, 111]:
        x = np.random.normal(size=(1, N))
        X = dst1(torch.tensor(x).float())
        y = idst1(X).numpy()
        assert np.abs(x - y).max() < EPS, x


def test_dst():
    for norm in [None, "ortho"]:
        for N in [2, 3, 5, 32, 111]:
            x = np.random.normal(
                size=(
                    1,
                    N,
                )
            )
            ref = fftpack.dst(x, type=2, norm=norm)
            act = dst(torch.tensor(x).float(), norm=norm).numpy()
            assert np.abs(ref - act).max() < EPS, (norm, N)

        for d in [2, 3, 4, 11]:
            x = np.random.normal(size=(2,) * d)
            ref = fftpack.dst(x, type=2, norm=norm)
            act = dst(torch.tensor(x).float(), norm=norm).numpy()
            assert np.abs(ref - act).max() < EPS, (norm, d)


def test_idst():
    for norm in [None, "ortho"]:
        for N in [5, 2, 32, 111]:
            x = np.random.normal(size=(1, N))
            X = dst(torch.tensor(x).float(), norm=norm)
            y = idst(X, norm=norm).numpy()
            assert np.abs(x - y).max() < EPS, x


def test_dst_2d():
    for N1 in [2, 5, 32]:
        x = np.random.normal(size=(1, N1, N1))
        ref = fftpack.dst(x, axis=2, type=2)
        ref = fftpack.dst(ref, axis=1, type=2)
        act = dst_2d(torch.tensor(x).float()).numpy()
        assert np.abs(ref - act).max() < EPS, (ref, act)


def test_idst_2d():
    for N1 in [2, 5, 32]:
        x = np.random.normal(size=(1, N1, N1))
        X = dst_2d(torch.tensor(x).float())
        y = idst_2d(X).numpy()
        assert np.abs(x - y).max() < EPS, x


def test_dst_3d():
    for N1 in [2, 5, 32]:
        x = np.random.normal(size=(1, N1, N1, N1))
        ref = fftpack.dst(x, axis=3, type=2)
        ref = fftpack.dst(ref, axis=2, type=2)
        ref = fftpack.dst(ref, axis=1, type=2)
        act = dst_3d(torch.tensor(x).float()).numpy()
        assert np.abs(ref - act).max() < EPS, (ref, act)


def test_idst_3d():
    for N1 in [2, 5, 32]:
        x = np.random.normal(size=(1, N1, N1, N1))
        X = dst_3d(torch.tensor(x).float())
        y = idst_3d(X).numpy()
        assert np.abs(x - y).max() < EPS, x
