"""Project config: YAML defaults overridable by GHW_* environment variables."""

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from common.paths import CONFIGS_DIR


class Settings(BaseSettings):
    """Loads configs/default.yaml; env vars (prefix GHW_) take precedence over the YAML."""

    model_config = SettingsConfigDict(
        env_prefix="GHW_",
        yaml_file=CONFIGS_DIR / "default.yaml",
        extra="ignore",
    )

    seed: int = 1337
    project_name: str = "grounded-hw-llm"
    log_dir: str = "experiments"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        # Precedence: constructor kwargs > env vars > YAML defaults.
        return (
            init_settings,
            env_settings,
            YamlConfigSettingsSource(settings_cls),
        )


def load_settings(**overrides) -> Settings:
    """Convenience loader; keyword overrides win over env and YAML."""
    return Settings(**overrides)
