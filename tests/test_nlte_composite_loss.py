import numpy as np
import torch

from ffno.loss.nlte_composite_loss import compute_Sv_all_lines_T_batched, kB

H = 6.62607015e-34
C = 2.99792458e8


def test_source_exponent_reconstructs_departure_coefficients_from_populations():
    temperature = torch.tensor([[5000.0]], dtype=torch.float32)
    log10_lte = torch.tensor([[[10.0], [8.0]]], dtype=torch.float32)
    log10_departure = torch.tensor([[[0.2], [-0.1]]], dtype=torch.float32)
    log10_nlte = log10_lte + log10_departure

    _, source_exponent = compute_Sv_all_lines_T_batched(
        T=temperature,
        logb=log10_nlte,
        log_lte=log10_lte,
        chi=torch.tensor([2.0e-19], dtype=torch.float32),
        lines=torch.tensor([[0, 1]], dtype=torch.long),
        nu=torch.ones(1),
        K_prefactor=torch.ones(1),
        return_x=True,
    )

    expected = np.log(10.0) * (0.2 - (-0.1)) + 2.0e-19 / (float(kB) * 5000.0)
    torch.testing.assert_close(source_exponent, torch.tensor([[[expected]]], dtype=torch.float32))


def test_chi_lookup_includes_zero_energy_ground_state():
    temperature = torch.tensor([[6000.0]], dtype=torch.float32)
    log10_lte = torch.zeros((1, 3, 1), dtype=torch.float32)
    chi_level_1 = 1.6e-18

    _, source_exponent = compute_Sv_all_lines_T_batched(
        T=temperature,
        logb=log10_lte.clone(),
        log_lte=log10_lte,
        chi=torch.tensor([chi_level_1, 1.9e-18], dtype=torch.float32),
        lines=torch.tensor([[0, 1]], dtype=torch.long),
        nu=torch.ones(1),
        K_prefactor=torch.ones(1),
        return_x=True,
    )

    expected = chi_level_1 / (float(kB) * 6000.0)
    torch.testing.assert_close(source_exponent, torch.tensor([[[expected]]], dtype=torch.float32))


def test_lte_populations_give_the_planck_function():
    # Hα: with b_l = b_u the line source function is B_nu(T) = (2 h nu^3 / c^2) / (exp(h nu / k T) - 1)
    temperature = torch.tensor([[5000.0, 8000.0]], dtype=torch.float64)
    nu = C / 656.28e-9
    log10_lte = torch.tensor([[[12.0, 11.0], [9.0, 8.5]]], dtype=torch.float64)

    source = compute_Sv_all_lines_T_batched(
        T=temperature,
        logb=log10_lte.clone(),
        log_lte=log10_lte,
        chi=torch.tensor([H * nu], dtype=torch.float64),
        lines=torch.tensor([[0, 1]], dtype=torch.long),
        nu=torch.tensor([nu], dtype=torch.float64),
        K_prefactor=torch.tensor([2 * H * nu**3 / C**2], dtype=torch.float64),
        eps=0.0,
        denom_floor=0.0,
    )

    planck = 2 * H * nu**3 / C**2 / np.expm1(H * nu / (float(kB) * temperature.numpy()))
    np.testing.assert_allclose(source.numpy()[0, 0], planck[0], rtol=1e-6)
