"""Every module of the pack imports and registers what it should."""
import importlib.util
import sys

import pytest

from _harness import REPO, SERVER, load

NODE_MODULES = ["nodes", "clown_chain", "clown_keyframe", "clown_context_noise", "keystone_attention",
                "clown_hybrid_windows", "window_director", "geiru_latent_io", "geiru_context_trim",
                "geiru_join_clips"]

ALL_NODES = {
    "H3ClownContextExperimental": "Geiru Context",
    "H3BlockTailAnchorExperimental": "Geiru Anchoring",
    "H3ClownShotCounter": "Geiru Shot Counter",
    "H3ClownChain": "Geiru Chain",
    "H3ClownKeyframe": "Geiru Keystone",
    "H3ClownLateLock": "Geiru Late Lock",
    "H3ClownContextNoise": "Geiru Context Noise",
    "GeiruKeystoneAttention": "Geiru Keystone Attention",
    "H3ClownHybridWindows": "Geiru Hybrid Windows",
    "GeiruWindowDirector": "Geiru Window Director",
    "GeiruSaveLatent": "Geiru Save Latent",
    "GeiruLoadLatent": "Geiru Load Latent",
    "GeiruH3ContextTrimExperimental": "Geiru Context Trim",
    "GeiruJoinClips": "Geiru Join Clips",
}


@pytest.mark.parametrize("name", NODE_MODULES)
def test_module_imports_with_node_mappings(name):
    mod = load(name)
    assert set(mod.NODE_CLASS_MAPPINGS) == set(mod.NODE_DISPLAY_NAME_MAPPINGS)
    for cls in mod.NODE_CLASS_MAPPINGS.values():
        assert cls.CATEGORY == "Geiru Context Suite"
        types = cls.INPUT_TYPES()
        assert "required" in types
        assert len(cls.RETURN_TYPES) == len(getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES))
        assert callable(getattr(cls, cls.FUNCTION))


def test_the_pack_logs_instead_of_printing():
    """R7: console lines go through logging (with a [Geiru ...] prefix, checked on every test's lines in conftest),
    so they can be filtered. No print() left in the pack's modules."""
    import re
    for path in sorted(REPO.glob("*.py")):          # the pack's modules (tools/ are command-line scripts)
        src = path.read_text(encoding="utf-8")
        assert not re.search(r"(?<![\w.])print\(", src), f"{path.name} still prints"


def test_helper_module_imports():
    mod = load("geiru_balanced_attention")
    assert callable(mod.add_keystone_attention)
    # one engine: the node and Hybrid Windows both use it, each with its own key
    assert load("keystone_attention").add_keystone_attention is mod.add_keystone_attention
    assert load("clown_hybrid_windows").add_keystone_attention is mod.add_keystone_attention
    assert load("keystone_attention").KEY != load("clown_hybrid_windows").KA_KEY


def test_package_init_exports_every_node():
    """Run the real __init__.py (as a separate package) and check the node list ComfyUI would see."""
    name = "geiru_context_suite_full_import"
    spec = importlib.util.spec_from_file_location(name, REPO / "__init__.py",
                                                  submodule_search_locations=[str(REPO)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    routes = dict(SERVER.routes.handlers)
    try:
        spec.loader.exec_module(mod)
        assert mod.NODE_DISPLAY_NAME_MAPPINGS == ALL_NODES
        assert set(mod.NODE_CLASS_MAPPINGS) == set(ALL_NODES)
        assert mod.WEB_DIRECTORY == "./web"
        assert mod.NODE_CLASS_MAPPINGS["H3ClownChain"].CATEGORY == "Geiru Context Suite"
    finally:
        SERVER.routes.handlers.clear()
        SERVER.routes.handlers.update(routes)
        for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[k]


def test_routes_registered():
    for name in NODE_MODULES:
        load(name)
    assert set(SERVER.routes.handlers) >= {
        ("GET", "/clown/saved_shot"),
        ("POST", "/clown_chain/slot_exists"),
        ("POST", "/clown_chain/clear_latents"),
        ("GET", "/geiru_window_director/status"),
        ("GET", "/geiru_window_director/thumb"),
        ("POST", "/geiru_window_director/reset"),
        ("POST", "/geiru_window_director/branch"),
        ("POST", "/geiru_window_director/restore"),
        ("GET", "/geiru_window_director/takes"),
        ("POST", "/geiru_window_director/delete"),
    }
