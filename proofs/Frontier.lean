import Frontier.Layers.Prob
import Frontier.Layers.LayerTags
import Frontier.Layers.Protocol
import Frontier.Bridge.RewardIdentity
import Frontier.Estimator.Variance
import Frontier.Estimator.Baseline
import Frontier.Estimator.Direct
import Frontier.Mechanism.Reward
import Frontier.Mechanism.NonImplication
import Frontier.Mechanism.BayesAct
import Frontier.Mechanism.Bimodal
import Frontier.Mechanism.BimodalBayesAct
import Frontier.Mechanism.RewardIdentityFailure
import Frontier.Grid.Params
import Frontier.Grid.BridgeGrid
import Frontier.Grid.VarianceGrid
import Frontier.Grid.BaselineGrid
import Frontier.Grid.MechanismGrid
import Frontier.Grid.DirectGrid
import Frontier.Audit.InformationState
import Frontier.Grid.InformationStateGrid
import Frontier.Audit.JointPolicy
import Frontier.Grid.JointPolicyGrid
import Frontier.Audit.RewardComparison
import Frontier.Grid.RewardComparisonGrid
import Frontier.Audit.EstimatorComparison
import Frontier.Grid.EstimatorComparisonGrid
import Frontier.Audit.PolicyOptimization
import Frontier.Audit.PaperAccuracy
import Frontier.Audit.SegmentTraining
import Frontier.Audit.PromptComparison

/-!
# Frontier

Proof package for the rubric-RLCR estimator and mechanism rows of spec #57,
extended by the T1 information-state witnesses of ticket #126, the T2
joint-policy bridges of ticket #127, the T3 reward-shape comparison of ticket
#128, and the T4 frozen-rollout estimator witnesses of ticket #129.

`Layer: agnostic` (umbrella file).

This umbrella file imports every leaf module of the package: the three layer modules
(`Layers/Prob`, `Layers/LayerTags`, `Layers/Protocol`), the bridge module
(`Bridge/RewardIdentity`), the three estimator modules (`Estimator/Variance`,
`Estimator/Baseline`, `Estimator/Direct`), the six mechanism modules
(`Mechanism/Reward`, `Mechanism/NonImplication`, `Mechanism/BayesAct`, `Mechanism/Bimodal`,
`Mechanism/BimodalBayesAct`, `Mechanism/RewardIdentityFailure`), the six grid modules
(`Grid/Params`, `Grid/BridgeGrid`, `Grid/VarianceGrid`, `Grid/BaselineGrid`,
`Grid/MechanismGrid`, `Grid/DirectGrid`), the two T1 audit modules
(`Audit/InformationState`, `Grid/InformationStateGrid`), the two T2 joint-policy modules
(`Audit/JointPolicy`, `Grid/JointPolicyGrid`), the two T3 reward-shape modules
(`Audit/RewardComparison`, `Grid/RewardComparisonGrid`), and the two T4 audit modules
(`Audit/EstimatorComparison`, `Grid/EstimatorComparisonGrid`), and the T5 finite-policy
optimisation module (`Audit/PolicyOptimization`), and the paper-accuracy audit module
(`Audit/PaperAccuracy`) — thirty-one leaf modules in total.

`lakefile.toml` sets `globs = ["Frontier", "Frontier.+"]`, and `defaultTargets = ["Frontier"]`,
so `lake build` compiles this file, its whole import closure, and every globbed module.
Nothing here asserts a theorem; the mathematics lives in the leaf modules.
-/
