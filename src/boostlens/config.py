"""Every number that changes how a model is diagnosed.

Change a default here, pass `BoostLens(..., settings=Settings(gap=0.1))`, or set an environment
variable such as `BOOSTLENS_GAP=0.1`. Arguments win over environment variables.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BOOSTLENS_", extra="forbid", frozen=True)

    # Splits
    n_folds: int = Field(5, ge=2)  # with groups only, also the least number of groups
    test_share: float = Field(0.2, gt=0, lt=0.5)  # latest rows, random rows or groups
    combined_test_share: float = Field(0.3, gt=0, lt=1)  # with time and group, this share of both
    min_validation_rows: int = Field(10, ge=1)

    # A problem is reported when it exceeds both the fold-to-fold noise and a minimum size.
    # The `_relative` sizes apply to `neg_*` metrics (errors and losses), whose scale depends on
    # the data. The others apply to scores such as AUC or R².
    noise_multiplier: float = Field(1.0, ge=0)  # times the standard deviation across folds
    gap: float = Field(0.07, ge=0)  # overfitting: train minus validation
    gap_relative: float = Field(0.25, ge=0)  # the same, as a share of the validation error
    skill: float = Field(0.2, ge=0, le=1)  # underfitting: from a no-feature guess to perfect
    rounds: float = Field(0.005, ge=0)  # boosting rounds: score lost after the peak, or gained late
    rounds_relative: float = Field(0.02, ge=0)

    # Leakage: how good is too good. AUC for classifiers, R² for regressors, whatever the metric.
    leak_feature_auc: float = Field(0.98, ge=0.5, le=1)  # one feature on its own
    leak_feature_r2: float = Field(0.95, ge=0, le=1)
    leak_model_auc: float = Field(0.99, ge=0.5, le=1)  # the whole model
    leak_model_r2: float = Field(0.98, ge=0, le=1)
    dominance_share: float = Field(0.8, gt=0, le=1)  # one feature's part of all contributions

    # Data
    duplicate_share: float = Field(0.01, ge=0, le=1)  # rows that repeat another row
    conflict_share: float = Field(0.01, ge=0, le=1)  # same features, different target
    conflict_spread: float = Field(1.0, ge=0)  # regression: target range, in standard deviations
    id_unique_share: float = Field(0.95, gt=0, le=1)  # distinct values in a non-decimal column

    # Imbalance and shift
    imbalance_share: float = Field(0.1, gt=0, lt=0.5)  # the rarer class is below this share
    min_minority_rows: int = Field(20, ge=1)  # rarer-class rows in the smallest validation fold
    shift_auc: float = Field(0.55, ge=0.5, le=1)  # a model separating train from validation rows
    shift_inner_folds: int = Field(3, ge=2)
    shift_max_rows: int = Field(20_000, ge=100)  # rows per fold used to look for shift

    # Applying experiments: a change must beat the fold noise and also this minimum size.
    min_gain: float = Field(0.005, ge=0)  # same size as `rounds`
    min_gain_relative: float = Field(0.02, ge=0)  # for `neg_*` metrics, as a share of the error
    max_seconds: float = Field(900, gt=0)  # no experiment starts after this much time
    max_features_added: int = Field(5, ge=0)  # new features built from your columns, in total
    # auto(): LLM prices are read as USD per million tokens, without any conversion.
    auto_max_cost_usd: float = Field(0.5, ge=0)

    curve_points: int = Field(25, ge=5)  # how many boosting rounds are scored along the way
    small_refit_share: float = Field(0.5, ge=0, le=1)  # warn when folds train on less than this

    def changed(self) -> dict:
        """The values that differ from the defaults."""
        fields = type(self).model_fields
        return {k: v for k, v in self.model_dump().items() if v != fields[k].default}
