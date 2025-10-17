import torch_dct as dct
import scipy.fftpack as fftpack
import numpy as np
import torch

np.random.seed(1)

EPS = 1e-10


def test_dst1():
    for N in [2, 5, 32, 111]:
        x = np.random.normal(size=(1, N,))
        ref = fftpack.dst(x, type=1)
        act = dct.dst1(torch.tensor(x)).numpy()
        assert np.abs(ref - act).max() < EPS, ref

    for d in [2, 3, 4]:
        x = np.random.normal(size=(2,) * d)
        ref = fftpack.dst(x, type=1)
        act = dct.dst1(torch.tensor(x)).numpy()
        assert np.abs(ref - act).max() < EPS, ref


def test_idst1():
    for N in [2, 5, 32, 111]:
        x = np.random.normal(size=(1, N))
        X = dct.dst1(torch.tensor(x))
        y = dct.idst1(X).numpy()
        assert np.abs(x - y).max() < EPS, x


def test_dst():
    for norm in [None, 'ortho']:
        for N in [2, 3, 5, 32, 111]:
            x = np.random.normal(size=(1, N,))
            ref = fftpack.dst(x, type=2, norm=norm)
            act = dct.dst(torch.tensor(x), norm=norm).numpy()
            assert np.abs(ref - act).max() < EPS, (norm, N)

        for d in [2, 3, 4, 11]:
            x = np.random.normal(size=(2,) * d)
            ref = fftpack.dst(x, type=2, norm=norm)
            act = dct.dst(torch.tensor(x), norm=norm).numpy()
            assert np.abs(ref - act).max() < EPS, (norm, d)


def test_idst():
    for norm in [None, 'ortho']:
        for N in [5, 2, 32, 111]:
            x = np.random.normal(size=(1, N))
            X = dct.dst(torch.tensor(x), norm=norm)
            y = dct.idst(X, norm=norm).numpy()
            assert np.abs(x - y).max() < EPS, x


def test_cuda():
    if torch.cuda.is_available():
        device = torch.device('cuda:0')

        for N in [2, 5, 32, 111]:
            x = np.random.normal(size=(1, N,))
            ref = fftpack.dst(x, type=1)
            act = dct.dst1(torch.tensor(x, device=device)).cpu().numpy()
            assert np.abs(ref - act).max() < EPS, ref

        for d in [2, 3, 4]:
            x = np.random.normal(size=(2,) * d)
            ref = fftpack.dst(x, type=1)
            act = dct.dst1(torch.tensor(x, device=device)).cpu().numpy()
            assert np.abs(ref - act).max() < EPS, ref

        for norm in [None, 'ortho']:
            for N in [2, 3, 5, 32, 111]:
                x = np.random.normal(size=(1, N,))
                ref = fftpack.dst(x, type=2, norm=norm)
                act = dct.dst(torch.tensor(x, device=device), norm=norm).cpu().numpy()
                assert np.abs(ref - act).max() < EPS, (norm, N)

            for d in [2, 3, 4, 11]:
                x = np.random.normal(size=(2,) * d)
                ref = fftpack.dst(x, type=2, norm=norm)
                act = dct.dst(torch.tensor(x, device=device), norm=norm).cpu().numpy()
                assert np.abs(ref - act).max() < EPS, (norm, d)

            for N in [5, 2, 32, 111]:
                x = np.random.normal(size=(1, N))
                X = dct.dst(torch.tensor(x, device=device), norm=norm)
                y = dct.idst(X, norm=norm).cpu().numpy()
                assert np.abs(x - y).max() < EPS, x


def test_dst_2d():
    for norm in [None, 'ortho']:
        for N1 in [2, 5, 32]:
            for N2 in [2, 5, 32]:
                x = np.random.normal(size=(1, N1, N2))
                ref = fftpack.dst(x, axis=2, type=2, norm=norm)
                ref = fftpack.dst(ref, axis=1, type=2, norm=norm)
                act = dct.dst_2d(torch.tensor(x), norm=norm).numpy()
                assert np.abs(ref - act).max() < EPS, (norm, ref, act)


def test_idst_2d():
    for norm in [None, 'ortho']:
        for N1 in [2, 5, 32]:
            for N2 in [2, 5, 32]:
                x = np.random.normal(size=(1, N1, N2))
                X = dct.dst_2d(torch.tensor(x), norm=norm)
                y = dct.idst_2d(X, norm=norm).numpy()
                assert np.abs(x - y).max() < EPS, (norm, x)


def test_dst_3d():
    for norm in [None, 'ortho']:
        for N1 in [2, 5, 32]:
            for N2 in [2, 5, 32]:
                for N3 in [2, 5, 32]:
                    x = np.random.normal(size=(1, N1, N2, N3))
                    ref = fftpack.dst(x, axis=3, type=2, norm=norm)
                    ref = fftpack.dst(ref, axis=2, type=2, norm=norm)
                    ref = fftpack.dst(ref, axis=1, type=2, norm=norm)
                    act = dct.dst_3d(torch.tensor(x), norm=norm).numpy()
                    assert np.abs(ref - act).max() < EPS, (norm, ref, act)


def test_idst_3d():
    for norm in [None, 'ortho']:
        for N1 in [2, 5, 32]:
            for N2 in [2, 5, 32]:
                for N3 in [2, 5, 32]:
                    x = np.random.normal(size=(1, N1, N2, N3))
                    X = dct.dst_3d(torch.tensor(x), norm=norm)
                    y = dct.idst_3d(X, norm=norm).numpy()
                    assert np.abs(x - y).max() < EPS, (norm, x)

