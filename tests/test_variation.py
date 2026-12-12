from datetime import UTC, datetime

import pytest

from conductor_studio.models import SessionSettings
from conductor_studio.variation import SLOT_IDS, create_manifest


@pytest.mark.parametrize("count", range(2, 9))
def test_policy_constructs_one_queued_batch_without_assignments(count):
    value = create_manifest(
        SessionSettings(
            prompt="Theme", provider="openai", model="model", variation_count=count
        ),
        core_version="0.5.3",
        session_id="20260920-120000_abcd",
        now=datetime(2026, 9, 20, tzinfo=UTC),
    )
    assert tuple(slot.slot_id for slot in value.slots) == SLOT_IDS[:count]
    assert value.batch.core_version == "0.5.3"
    assert value.batch.generation_ids == []
    assert all("parameters" not in slot for slot in value.model_dump()["slots"])
