import Frontier.Layers.Protocol
import Frontier.Bridge.RewardIdentity
import Frontier.Estimator.Direct
import Frontier.Mechanism.Reward
import Frontier.Mechanism.BayesAct
import Frontier.Mechanism.Bimodal
import Frontier.Mechanism.BimodalBayesAct
import Frontier.Audit.InformationState
import Frontier.Audit.EstimatorComparison
import Frontier.Grid.EstimatorComparisonGrid
import Frontier.Audit.PolicyOptimization
import Frontier.Audit.SegmentTraining
import Frontier.Audit.PromptComparison

/-!
# Frontier — umbrella module for the rubric-RLCR proof package.

Imports the thirteen leaf modules carrying the 55 `@check`-bound theorems;
nothing here asserts a theorem, the mathematics lives in the leaf modules.
-/
