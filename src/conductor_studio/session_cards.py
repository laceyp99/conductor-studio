"""Clickable loop thumbnails for the History and Favorites lists.

Cards are plain data rendered by ``gr.HTML`` templates. The component value is
the selected card's ID, so callbacks read and write it like a dropdown.
"""

import json
from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Any

from .models import SessionManifest, VariantSlot
from .storage import StorageError

# Selecting a card updates the value.
CARD_JS = """
element.addEventListener('click', event => {
    const card = event.target.closest('[data-id]');
    if (!card || card.dataset.id === props.value) return;
    props.value = card.dataset.id;
    trigger('input');
});
"""

# Filters stay in the browser. They are not declared as component props because
# Gradio resets every declared prop whenever the server updates one of them.
# Only the browser knows the current selection and filter, so it clears the ones
# that new cards no longer support. ``refresh`` then lets the session viewer follow
# stars, retried audio and finished generations.
HISTORY_JS = (
    CARD_JS
    + """
props.starredOnly = false;
props.modelFilter = '';
element.addEventListener('click', event => {
    const chip = event.target.closest('[data-starred]');
    if (chip) props.starredOnly = chip.dataset.starred === 'true';
});
element.addEventListener('change', event => {
    if (event.target.matches('select')) props.modelFilter = event.target.value;
});
watch(['cards'], () => {
    if (props.value && !props.cards.some(card => card.id === props.value))
        props.value = '';
    if (!props.cards.some(card => card.model === props.modelFilter))
        props.modelFilter = '';
    // Options are updated in place, so the browser keeps the old position.
    const select = element.querySelector('select');
    if (select) select.value = props.modelFilter;
    trigger('refresh');
});
"""
)

# Follow the server's choice when the selected favorite is gone, or when opening
# the tab ``replaces`` it. A card clicked while that request was running is
# neither, so it stays selected.
FAVORITES_JS = (
    CARD_JS
    + """
watch(['cards'], () => {
    const shown = props.cards.find(card => card.current);
    if (!props.cards.some(card => card.id === props.value)
        || shown?.replaces === props.value) props.value = shown?.id ?? '';
});
"""
)

HISTORY_TEMPLATE = """${(() => {
    if (!cards.length) return '<p class="card-empty">No saved sessions yet.</p>';
    const text = raw => raw.replace(/[&<>"]/g, char => `&#${char.charCodeAt(0)};`);
    const starred = typeof starredOnly !== 'undefined' && starredOnly;
    const models = [...new Set(cards.map(card => card.model))].sort();
    const model = typeof modelFilter === 'undefined' ? '' : modelFilter;
    const shown = cards.filter(card =>
        (!starred || card.starred) && (!model || card.model === model));
    const chip = (on, label) => `<button type="button" class="history-chip"
        data-starred="${on}" aria-pressed="${on === starred}">${label}</button>`;
    return `<div class="history-filters">
        ${chip(false, `All ${cards.length}`)}
        ${chip(true, `★ Starred ${cards.filter(card => card.starred).length}`)}
        <select class="history-chip" aria-label="Filter by model">
            <option value="">All models</option>
            ${models.map(name => `<option
                value="${text(name)}">${text(name)}</option>`).join('')}
        </select></div>
    <div class="session-list">${shown.map(card => `<button type="button"
        class="loop-card" data-id="${card.id}"
        aria-pressed="${card.id === value}">${card.html}</button>`).join('')
        || '<p class="card-empty">No sessions match these filters.</p>'}</div>`;
})()}"""

FAVORITES_TEMPLATE = """<div class="session-list">${cards.map(card =>
    `<button type="button" class="loop-card" data-id="${card.id}"
        aria-pressed="${card.id === value}">${card.html}</button>`).join('')
    || '<p class="card-empty">Star a loop to keep it here.</p>'}</div>"""

VARIANT_TEMPLATE = """<div class="variant-strip">${cards.map(card =>
    `<button type="button" class="loop-card" data-id="${card.id}"
        aria-pressed="${card.id === value}">${card.html}</button>`).join('')}</div>"""


@lru_cache(maxsize=2048)
def _loop_svg(path: Path) -> str:
    # Studio writes each loop.json once, so its path identifies its contents.
    from .piano_roll import loop_thumbnail

    return loop_thumbnail(json.loads(path.read_text(encoding="utf-8")))


def _thumbnail(store: Any, session_id: str, slot: VariantSlot) -> str:
    if store is not None and slot.artifacts.loop:
        try:
            return _loop_svg(store.artifact_path(session_id, slot.artifacts.loop))
        except (StorageError, OSError, ValueError, TypeError, AttributeError):
            pass
    return '<span class="card-blank">No preview</span>'


def cover_slot(manifest: SessionManifest) -> VariantSlot:
    """Choose the loop that represents a session: starred first, then saved."""
    return max(
        manifest.slots, key=lambda slot: (slot.favorite, bool(slot.artifacts.loop))
    )


def _card_html(
    store: Any, manifest: SessionManifest, slot: VariantSlot, badge: str
) -> str:
    settings = manifest.settings
    title = escape(manifest.title)
    model = escape(settings.model)
    return (
        f"{_thumbnail(store, manifest.session_id, slot)}"
        f'<span class="card-model" title="{model}">{model.rsplit("/", 1)[-1]}</span>'
        f'<span class="card-line"><span>{escape(settings.key)} '
        f"{escape(settings.scale)} · {manifest.created_at:%Y-%m-%d}</span>"
        f"{badge}</span>"
        f'<span class="card-prompt" title="{title}">{title}</span>'
    )


def session_card(store: Any, manifest: SessionManifest) -> dict[str, Any]:
    stars = sum(slot.favorite for slot in manifest.slots)
    badge = (
        f'<span class="card-star" aria-label="{stars} starred">★ {stars}</span>'
        if stars
        else ""
    )
    return {
        "id": manifest.session_id,
        "model": manifest.settings.model,
        "starred": bool(stars),
        # Any saved change to the session must count as a card change.
        "updated": manifest.updated_at.isoformat(),
        "html": _card_html(store, manifest, cover_slot(manifest), badge),
    }


def favorite_card(
    store: Any, manifest: SessionManifest, slot: VariantSlot, *, current: bool
) -> dict[str, Any]:
    """Build a favorite's card; ``current`` marks the loop the server shows."""
    badge = f'<span class="card-variant">Variant {int(slot.slot_id)}</span>'
    return {
        "id": f"{manifest.session_id}|{slot.slot_id}",
        "current": current,
        "html": _card_html(store, manifest, slot, badge),
    }


def variant_card(store: Any, session_id: str, slot: VariantSlot) -> dict[str, Any]:
    """Build a variant card whose ID names its session, so it cannot go stale."""
    star = ' <span class="card-star" aria-label="starred">★</span>'
    return {
        "id": f"{session_id}|{slot.slot_id}",
        "html": (
            f"{_thumbnail(store, session_id, slot)}"
            f'<span class="card-line"><span>Variant {int(slot.slot_id)}'
            f"{star if slot.favorite else ''}</span></span>"
        ),
    }
