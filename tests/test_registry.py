from __future__ import annotations

import pytest

from nekotagger.errors import InputError
from nekotagger.taggers.camie_v2 import CamieV2Tagger
from nekotagger.taggers.oppai_oracle import OppaiOracleTagger
from nekotagger.taggers.pixai_v1 import PixAITagger
from nekotagger.taggers.registry import create_tagger, tagger_names


def test_registry_lists_and_constructs_supported_taggers() -> None:
    assert tagger_names() == ("oppai-oracle", "camie-v2", "pixai-v1")
    assert isinstance(
        create_tagger("oppai-oracle", variant=None, device="cpu"),
        OppaiOracleTagger,
    )
    assert isinstance(
        create_tagger("camie-v2", variant=None, device="cpu"),
        CamieV2Tagger,
    )
    assert isinstance(create_tagger("pixai-v1", variant=None, device="cpu"), PixAITagger)


@pytest.mark.parametrize("name", ["camie-v2", "pixai-v1"])
def test_only_oppai_oracle_accepts_variant(name: str) -> None:
    with pytest.raises(InputError, match="only supported by tagger oppai-oracle"):
        create_tagger(name, variant="v1", device="cpu")
