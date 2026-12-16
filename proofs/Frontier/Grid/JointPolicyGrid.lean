import Frontier.Layers.Protocol

namespace Frontier.Grid

/-- Kernel-checked stochastic latent-correctness witness: A has rates 0/1 with
weights 3/5,2/5, while B has constant rate 1/2. The joint reward favors A. -/
theorem grid_t2_stochastic_accuracy_inversion :
    (1 + ((3 / 5 : ℚ) * 0 ^ 2 + (2 / 5 : ℚ) * 1 ^ 2) / 2 = 6 / 5)
      ∧ (1 + ((1 / 2 : ℚ) ^ 2) / 2 = 9 / 8)
      ∧ ((9 / 8 : ℚ) < 6 / 5)
      ∧ ((3 / 5 : ℚ) * 0 + (2 / 5 : ℚ) * 1 = 2 / 5)
      ∧ ((2 / 5 : ℚ) < 1 / 2)
      ∧ ((3 / 5 : ℚ) * (0 - 2 / 5) ^ 2 + (2 / 5 : ℚ) * (1 - 2 / 5) ^ 2 = 6 / 25)
      ∧ ((6 / 25 : ℚ) + (2 / 5) ^ 2 = 2 / 5)
      ∧ ((0 : ℚ) + (1 / 2) ^ 2 = 1 / 4) := by
  norm_num

/-- Kernel-checked deterministic marginal counterexample: q=1/2 on a shared
answer is strictly worse than the finer reports q=1,0. -/
theorem grid_t2_deterministic_marginal_counterexample :
    ((1 / 2 : ℚ) * rewardOf true 1 (1 / 2) + (1 / 2 : ℚ) * rewardOf true 0 (1 / 2) = 9 / 8)
      ∧ ((1 / 2 : ℚ) * rewardOf true 1 1 + (1 / 2 : ℚ) * rewardOf true 0 0 = 5 / 4)
      ∧ ((9 / 8 : ℚ) < 5 / 4) := by
  norm_num [rewardOf]

end Frontier.Grid
