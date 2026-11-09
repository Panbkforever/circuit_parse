"""Human-reviewed PEGT scope and text rules, 2026-10-11."""
import re
import unicodedata

VERSION = 'pegt_user_scope_20261011.v1'
# A supply-port marker remains in scope: ground, arrow, Circle and T-shape.
POWER_BODY_CATEGORIES = frozenset({
    'battery', 'battery_pack', 'voltage_source', 'current_source',
    'power', 'power_source', 'power_supply', 'dc_source', 'ac_source',
})


def normalize_text(value):
    text = str(value if value is not None else '')
    text = ''.join(c for c in text if c not in '\u0304\u0305\u033f\u203e\u00af')
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'\\(?:overline|bar)\s*\{([^{}]*)\}', r'\1', text)
    text = re.sub(r'\\(?:overline|bar)\s+([A-Za-z0-9_]+)', r'\1', text)
    text = ''.join(c for c in text if c not in '\u0304\u0305\u033f\u203e\u00af*\u2217\u204e\ufe61\uff0a')
    return re.sub(r'\s+', '', text).casefold()


def power_body_exclusions(gt, components):
    """Remove only source bodies/ports, keeping every other member of a net.

    Reviewed object references remove misclassified batteries (e.g. capacitor)
    too. Newly predicted source bodies are excluded independently of GT matches.
    """
    if not isinstance(components, dict):
        components = {c['id']: c for c in components}
    object_ids = {o['id'] for o in gt['objects'] if normalize_text(o.get('category')) in POWER_BODY_CATEGORIES}
    endpoints = {e['id'] for e in gt['endpoints'] if e['object_id'] in object_ids}
    predicted = {c['id'] for c in components.values() if normalize_text(c.get('category')) in POWER_BODY_CATEGORIES}
    for o in gt['objects']:
        if o['id'] in object_ids:
            cid = o.get('source_ref', {}).get('frozen_component_id')
            if cid in components:
                predicted.add(cid)
    return endpoints, predicted
