import numpy as np
import pytest
import torch
import tempfile
import os

from src.identifier import ExcitationSignal, simulate_id, compute_frf
from src.dynamics import SystemParams


class TestExcitationSignal:
    def test_arm_displacement_constraint(self, exc):
        assert np.isclose(np.sum(exc.amps), 0.05, rtol=1e-6), (
            f"sum(amps) should equal A_total_max=0.05, got {np.sum(exc.amps):.6f}"
        )

    def test_arm_velocity_constraint(self, exc):
        vel_amps = exc.amps * 2 * np.pi * exc.freqs
        assert np.all(vel_amps <= 1.5), f"Velocity amplitude violates v_max: {vel_amps.max():.3f} m/s"

    def test_arm_acceleration_constraint(self, exc):
        acc_amps = exc.amps * (2 * np.pi * exc.freqs) ** 2
        assert np.all(acc_amps <= 10.0), f"Acceleration amplitude violates a_max: {acc_amps.max():.3f} m/s²"

    def test_frequencies_log_spaced(self, exc):
        log_diffs = np.diff(np.log(exc.freqs))
        assert np.allclose(log_diffs, log_diffs[0], rtol=1e-6), "Frequencies not log-spaced"

    def test_schroeder_phases(self, exc):
        K     = len(exc.freqs)
        k_idx = np.arange(K)
        assert np.allclose(exc.phases, -np.pi * k_idx * (k_idx - 1) / K), "Schroeder phases incorrect"

    def test_dft_matrix_shape(self, exc):
        K, N = exc.dft_matrix.shape
        assert K == len(exc.freqs)
        assert N == int((exc.T_total - exc.T_skip) * exc.fs)

    def test_x2_ref_callable(self, exc):
        x2_ref, x2_ref_dot = exc.eval(0.0)
        assert isinstance(x2_ref, float)
        assert isinstance(x2_ref_dot, float)
        assert 0.0 < x2_ref < 0.7


class TestSimulateId:
    """Uses the session-scoped sim_data fixture — simulate_id runs once for the class."""

    def test_returns_correct_array_lengths(self, sim_data, exc):
        N_expected = int((exc.T_total - exc.T_skip) * exc.fs)
        assert len(sim_data['x1_ddot'])   == N_expected
        assert len(sim_data['force_arm']) == N_expected
        assert len(sim_data['x1'])        == N_expected

    def test_base_displacement_within_loose_bounds(self, sim_data):
        assert np.max(np.abs(sim_data['x1'])) < 2.0, "Base displacement exceeded 2.0 m (simulation diverged)"

    def test_arm_stays_in_range(self, sim_data):
        assert np.all(sim_data['x2'] >= 0.0), "Arm position went negative"
        assert np.all(sim_data['x2'] <= 0.7), "Arm position exceeded d_max"

    def test_force_arm_is_nonzero(self, sim_data):
        assert np.std(sim_data['force_arm']) > 0.01, "force_arm appears constant (simulation error)"


class TestComputeFrf:
    def test_output_shape(self, exc):
        K         = len(exc.freqs)
        x1_ddot   = np.zeros(exc.dft_matrix.shape[1])
        force_arm = np.ones(exc.dft_matrix.shape[1])
        assert compute_frf(x1_ddot, force_arm, exc).shape == (2 * K,)

    def test_frf_peak_near_natural_frequency(self, exc):
        sys  = SystemParams(m1=15.0, k1=400.0, zeta1=0.05, k2=5000.0, m2=10.0, zeta2=0.707)
        data = simulate_id(sys, exc)
        features = compute_frf(data['x1_ddot'], data['force_arm'], exc)
        K        = len(exc.freqs)
        fn       = np.sqrt(sys.k1 / sys.m1) / (2 * np.pi)
        peak_freq = exc.freqs[np.argmax(features[:K])]
        assert fn / 3 < peak_freq < fn * 3, (
            f"FRF peak at {peak_freq:.3f} Hz, expected near {fn:.3f} Hz"
        )

    def test_frf_magnitudes_finite(self, exc):
        sys  = SystemParams(m1=20.0, k1=300.0, zeta1=0.10, k2=5000.0, m2=10.0, zeta2=0.707)
        data = simulate_id(sys, exc)
        features = compute_frf(data['x1_ddot'], data['force_arm'], exc)
        K = len(exc.freqs)
        assert np.all(np.isfinite(features[:K])), "FRF log-magnitudes must be finite"

    def test_frf_changes_with_params(self, exc):
        sys1 = SystemParams(m1=10.0, k1=100.0,  zeta1=0.05, k2=5000.0, m2=10.0, zeta2=0.707)
        sys2 = SystemParams(m1=30.0, k1=1000.0, zeta1=0.15, k2=5000.0, m2=10.0, zeta2=0.707)
        f1 = compute_frf(*[simulate_id(sys1, exc)[k] for k in ('x1_ddot', 'force_arm')], exc)
        f2 = compute_frf(*[simulate_id(sys2, exc)[k] for k in ('x1_ddot', 'force_arm')], exc)
        assert not np.allclose(f1, f2, rtol=0.01), "FRF features identical for different params"


class TestBaseIdentifierNet:
    """Uses n_features=24 for faster unit tests (the actual pipeline uses 2K=48)."""

    def test_output_shape(self):
        from src.identifier import BaseIdentifierNet
        net = BaseIdentifierNet(n_features=24)
        m1, k1, zeta1 = net.predict(torch.randn(8, 24))
        assert m1.shape == k1.shape == zeta1.shape == (8,)

    def test_m1_positive(self):
        from src.identifier import BaseIdentifierNet
        m1, _, _ = BaseIdentifierNet(n_features=24).predict(torch.randn(32, 24))
        assert torch.all(m1 > 0), "m1 must be positive"

    def test_k1_positive(self):
        from src.identifier import BaseIdentifierNet
        _, k1, _ = BaseIdentifierNet(n_features=24).predict(torch.randn(32, 24))
        assert torch.all(k1 > 0), "k1 must be positive"

    def test_zeta1_in_bounds(self):
        from src.identifier import BaseIdentifierNet
        _, _, zeta1 = BaseIdentifierNet(n_features=24).predict(torch.randn(64, 24))
        assert torch.all(zeta1 >= 0.05), "zeta1 below minimum 0.05"
        assert torch.all(zeta1 <= 0.15), "zeta1 above maximum 0.15"

    def test_loss_decreases_with_training(self):
        from src.identifier import BaseIdentifierNet
        net = BaseIdentifierNet(n_features=24)
        torch.manual_seed(0)
        X = torch.randn(200, 24)
        y = torch.stack([
            torch.rand(200) * 20.0  + 10.0,   # m1  ∈ [10, 30]
            torch.rand(200) * 900.0 + 100.0,   # k1  ∈ [100, 1000]
            torch.rand(200) * 0.10  + 0.05,    # ζ1  ∈ [0.05, 0.15]
        ], dim=1)
        opt         = torch.optim.Adam(net.parameters(), lr=1e-3)
        loss_before = net.compute_loss(X, y).item()
        for _ in range(100):
            opt.zero_grad()
            net.compute_loss(X, y).backward()
            opt.step()
        assert net.compute_loss(X, y).item() < loss_before * 0.5


class TestGenerateDataset:
    def test_output_shapes(self, exc):
        from src.identifier import generate_dataset
        X, y = generate_dataset(n_samples=4, exc=exc, n_jobs=1, seed=0)
        assert X.shape == (4, 2 * len(exc.freqs))
        assert y.shape == (4, 3)

    def test_y_params_in_valid_range(self, exc):
        from src.identifier import generate_dataset
        X, y = generate_dataset(n_samples=8, exc=exc, n_jobs=1, seed=1)
        m1, k1, z1 = y[:, 0], y[:, 1], y[:, 2]
        assert np.all(m1 >= 9.9)  and np.all(m1 <= 30.1)
        assert np.all(k1 >= 99.0) and np.all(k1 <= 1001.0)
        assert np.all(z1 >= 0.049) and np.all(z1 <= 0.151)

    def test_features_vary_across_samples(self, exc):
        from src.identifier import generate_dataset
        X, _ = generate_dataset(n_samples=8, exc=exc, n_jobs=1, seed=2)
        assert np.std(X[:, 0]) > 0.01, "Log-magnitude features are constant"


class TestTrainIdentifier:
    def test_returns_history_with_loss_keys(self, exc):
        from src.identifier import generate_dataset, BaseIdentifierNet, train_identifier
        X, y   = generate_dataset(n_samples=40, exc=exc, n_jobs=1, seed=5)
        net    = BaseIdentifierNet(n_features=X.shape[1])
        with tempfile.TemporaryDirectory() as tmp:
            path    = os.path.join(tmp, "test.pt")
            history = train_identifier(net, X, y, epochs=5, batch_size=8, save_path=path)
            assert 'train_loss' in history and 'val_loss' in history
            assert len(history['train_loss']) == 5
            assert os.path.exists(path)

    def test_val_loss_lower_than_initial(self, exc):
        from src.identifier import generate_dataset, BaseIdentifierNet, train_identifier
        X, y = generate_dataset(n_samples=100, exc=exc, n_jobs=1, seed=6)
        net  = BaseIdentifierNet(n_features=X.shape[1])
        with tempfile.TemporaryDirectory() as tmp:
            history = train_identifier(net, X, y, epochs=50, batch_size=16,
                                       save_path=os.path.join(tmp, "test.pt"))
        assert history['val_loss'][-1] < history['val_loss'][0] * 0.8


class TestBaseIdentifier:
    def test_load_and_run_test_returns_system_params(self, exc):
        from src.identifier import generate_dataset, BaseIdentifierNet, train_identifier, BaseIdentifier
        X, y = generate_dataset(n_samples=50, exc=exc, n_jobs=1, seed=10)
        net  = BaseIdentifierNet(n_features=X.shape[1])
        with tempfile.TemporaryDirectory() as tmp:
            path = tmp + "/id.pt"
            train_identifier(net, X, y, epochs=2, batch_size=16, save_path=path)
            identifier = BaseIdentifier.load(path)

        true_sys = SystemParams(m1=15.0, k1=400.0, zeta1=0.08, k2=5000.0, m2=10.0, zeta2=0.707)
        result   = identifier.run_test(true_sys)

        assert isinstance(result, SystemParams)
        assert result.m1 > 0 and result.k1 > 0
        assert 0.05 <= result.zeta1 <= 0.15
        assert result.m2 == 10.0 and result.zeta2 == 0.707
