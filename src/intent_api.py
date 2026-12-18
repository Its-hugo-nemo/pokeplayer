"""Semantic intent surface (V16) — one closed intent list per screen.

The language model never emits GBA buttons or cursor moves. It chooses one semantic
intent from the list built for the current stable screen. A deterministic handler
drives the menu, verifies the selected row and a RAM postcondition, and returns
ok/refused/aborted. Incidental menus are closed by code, not exposed as a button menu.

This table is the single declared vocabulary for model-visible actions. Tests check
that every registry tool on a screen is declared here and that every ui_screen has an
explicit entry (semantic intents or NO_SEMANTIC_ACTIONS).
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, Optional, Set

# Screens that only exist because a handler opened a menu. No model decision belongs
# here: the engine/code closes them back to the stable game screen (close_menu).
INCIDENTAL_MENU_SCREENS: FrozenSet[str] = frozenset({
    "START_MENU", "BAG_MENU", "PC_STORAGE", "SUMMARY_SCREEN",
})

# Unknown/unclassified screens (e.g. OTHER_MENU) are decision screens: fail closed with
# semantic prompt choices, never auto-close them as incidental. Only the four menus above
# are safe to close automatically.
SUBSTAGE_INTENTS: Dict[str, FrozenSet[str]] = {
    "shop_purchase": frozenset({"shop_buy", "exit_shop"}),
    "shop_quantity": frozenset({"shop_buy", "exit_shop"}),
    "pc_box_select": frozenset({"pc_deposit", "pc_withdraw"}),
    "pc_deposit_quantity": frozenset({"pc_deposit", "pc_withdraw"}),
    "pc_withdraw_quantity": frozenset({"pc_deposit", "pc_withdraw"}),
    "move_learn_prompt": frozenset({"learn_move_replace", "skip_new_move"}),
    "move_learn_forget": frozenset({"learn_move_replace", "skip_new_move"}),
    "move_learn_confirm": frozenset({"learn_move_replace", "skip_new_move"}),
    "bag_item_select": frozenset({"close_menu"}),
    "bag_item_use": frozenset({"close_menu"}),
    "bag_target_select": frozenset({"close_menu"}),
    "battle_action": frozenset({"battle_move", "battle_struggle", "battle_switch",
                                "battle_use_item", "battle_catch", "battle_run"}),
    "battle_move_select": frozenset({"battle_move", "battle_switch", "battle_use_item"}),
    "battle_target_select": frozenset({"battle_move"}),
}

# Explicitly mapped screens. `*` means any tool from the named group may be exposed
# depending on live RAM facts. The builder still produces the concrete option enums.
_BATTLE = frozenset({
    "battle_move", "battle_struggle", "battle_switch", "battle_use_item",
    "battle_catch", "battle_run", "battle_continue", "safari_action",
})
_OVERWORLD = frozenset({
    "explore_frontier", "enter_door", "read_sign", "interact_poi", "cross_border",
    "hunt_wild_pokemon", "navigate_to_map", "heal_party", "open_shop", "set_party_lead",
    "teach_tm_hm", "use_field_move", "pc_deposit", "pc_withdraw", "shop_buy",
    "exit_shop", "close_menu", "advance_dialogue", "confirm_prompt", "decline_prompt",
})

SCREEN_INTENTS: Dict[str, FrozenSet[str]] = {
    "EVOLUTION": frozenset({"wait_evolution"}),
    "NAMING": frozenset({"enter_name", "accept_default_name"}),
    "MOVE_LEARN": frozenset({"learn_move_replace", "skip_new_move"}),
    "MOVE_LEARN_PROMPT": frozenset({"learn_move_replace", "skip_new_move"}),
    "BUY_MENU": frozenset({"shop_buy", "exit_shop"}),
    "BATTLE_ACTION": frozenset({"battle_move", "battle_struggle", "battle_switch",
                                "battle_use_item", "battle_catch", "battle_run"}),
    "BATTLE_MOVE": frozenset({"battle_move", "battle_struggle", "battle_switch",
                              "battle_use_item", "battle_catch", "battle_run"}),
    "BATTLE_TARGET": frozenset({"battle_move", "battle_struggle", "battle_switch",
                                "battle_use_item", "battle_catch", "battle_run"}),
    "BATTLE_TEXT": frozenset({"battle_continue", "safari_action"}),
    "PARTY_MENU": frozenset({"battle_switch", "cancel_switch"}),
    "OVERWORLD": _OVERWORLD,
    "TITLE_MENU": frozenset({"advance_dialogue"}),
    "OAK_INTRO": frozenset({"advance_dialogue", "confirm_prompt", "decline_prompt"}),
    "DIALOGUE": frozenset({"advance_dialogue", "confirm_prompt", "decline_prompt"}),
    "START_MENU": frozenset({"close_menu"}),
    "BAG_MENU": frozenset({"close_menu"}),
    "PC_STORAGE": frozenset({"close_menu"}),
    "SUMMARY_SCREEN": frozenset({"close_menu"}),
    "OTHER_MENU": frozenset({"advance_dialogue", "confirm_prompt", "decline_prompt"}),
    "OTHER_PROMPT": frozenset({"advance_dialogue", "confirm_prompt", "decline_prompt"}),
}

# Every ui_screen the decoder can emit must appear above (directly or via group).
KNOWN_UI_SCREENS: FrozenSet[str] = frozenset({
    "TITLE", "TITLE_MENU", "OAK_INTRO", "NAMING", "OVERWORLD", "DIALOGUE",
    "BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "BATTLE_TEXT", "PARTY_MENU",
    "BAG_MENU", "BUY_MENU", "SHOP_MENU", "PC_STORAGE", "SUMMARY_SCREEN",
    "MOVE_LEARN", "MOVE_LEARN_PROMPT", "EVOLUTION", "START_MENU", "OTHER_MENU",
    "SAFARI_MENU", "OTHER_PROMPT", "SAVE_MENU", "LINK_MENU",
})

# Screens with no semantic model actions: code-only bounded recovery handles them.
NO_SEMANTIC_ACTIONS: FrozenSet[str] = frozenset({"TITLE", "SHOP_MENU", "SAFARI_MENU",
                                                  "SAVE_MENU", "LINK_MENU"})


def allowed_intents(ui_screen: str) -> Set[str]:
    if ui_screen in INCIDENTAL_MENU_SCREENS:
        return {"close_menu"}
    if ui_screen in NO_SEMANTIC_ACTIONS:
        return set()
    return set(SCREEN_INTENTS.get(ui_screen, ()))


def is_incidental_menu(ui_screen: str) -> bool:
    return ui_screen in INCIDENTAL_MENU_SCREENS


def classify_substage(state: Any) -> str:
    """Runtime sub-stage for the current RAM screen (used by registry + diagnostics)."""
    ui = str(getattr(state, "ui_screen", "") or "")
    if ui == "BUY_MENU":
        shop = getattr(state, "shop_items", None)
        return "shop_purchase" if shop else "shop_quantity"
    if ui == "PC_STORAGE":
        return "pc_box_select"
    if ui in ("MOVE_LEARN", "MOVE_LEARN_PROMPT"):
        return "move_learn_prompt" if ui.endswith("PROMPT") else "move_learn_forget"
    if ui == "BAG_MENU":
        dlg = str(getattr(state, "dialogue", "") or "").lower()
        return "bag_target_select" if "use on which" in dlg else "bag_item_select"
    if ui == "BATTLE_ACTION":
        return "battle_action"
    if ui == "BATTLE_MOVE":
        return "battle_move_select"
    if ui == "BATTLE_TARGET":
        return "battle_target_select"
    return ui.lower() if ui else "unknown"


def coverage_gaps(screens: Iterable[str]) -> Dict[str, str]:
    """Report decoder screens with neither an intent list nor an explicit NO_SEMANTIC entry."""
    gaps: Dict[str, str] = {}
    for sc in screens:
        if sc in SCREEN_INTENTS or sc in NO_SEMANTIC_ACTIONS:
            continue
        gaps[sc] = "no SCREEN_INTENTS entry and not in NO_SEMANTIC_ACTIONS"
    return gaps
