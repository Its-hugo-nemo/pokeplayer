"""BPGE Rev 1 (Pokemon LeafGreen USA/EU) RAM & ROM symbol registry with live .sym override."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Set

# Verified BPGE Rev 1 defaults from pokeleafgreen_rev1.sym
# (SHA1 7862c67bdecbe21d1d69ce082ce34327e1c6ed5e).
# Any symbols present in an accompanying .sym file at runtime override these defaults cleanly.
DEFAULT_SYMBOLS: Dict[str, int] = {
    # Core pointers & overworld
    "gSaveBlock1Ptr": 0x03005008,
    "gSaveBlock2Ptr": 0x0300500C,
    "gPokemonStoragePtr": 0x03005010,
    "gBackupMapLayout": 0x03005040,
    "gMain": 0x030030F0,
    "sLockFieldControls": 0x03000F9C,
    # Bill's PC storage cursor (static EWRAM symbols from the .sym file); used by
    # PCStorageFSM closed-loop navigation.
    "sCursorArea": 0x02039820,
    "sCursorPosition": 0x02039821,
    "gMapHeader": 0x02036DFC,
    "gObjectEvents": 0x02036E38,
    "gPlayerAvatar": 0x02037078,
    # Party & Battle RAM
    "gPlayerPartyCount": 0x02024029,
    "gEnemyPartyCount": 0x0202402A,
    "gEnemyParty": 0x0202402C,
    "gPlayerParty": 0x02024284,
    "gBattleTypeFlags": 0x02022B4C,
    "gBattlerPartyIndexes": 0x02023BCE,
    "gBattleMons": 0x02023BE4,
    "gSideStatuses": 0x02023DDE,
    "gDisableStructs": 0x02023E0C,
    "gBattleOutcome": 0x02023E8A,
    "gBattleWeather": 0x02023F1C,
    "gActionSelectionCursor": 0x02023FF8,
    "gMoveSelectionCursor": 0x02023FFC,
    "gBattlerControllerFuncs": 0x03004FE0,
    "gDisplayedStringBattle": 0x0202298C,
    "gStringVar4": 0x02021D18,
    # Menu & UI RAM
    "sStartMenuCursorPos": 0x020370F4,
    "sStartMenuWindowId": 0x0203ABE0,
    "gBagPockets": 0x0203988C,
    "gBagMenuState": 0x0203ACFC,
    "sShopData": 0x02039934,
    "sTextPrinters": 0x02020034,
    "sNamingScreen": 0x0203998C,
    "gPartyMenu": 0x0203B0A0,
    "sPartyMenuInternal": 0x0203B09C,
    "sOakSpeechResources": 0x0203B108,
    "gNumSafariBalls": 0x02039994,
    "gSafariZoneStepCounter": 0x02039996,
    # ROM callback2 & battle controller functions (Thumb bit stripped)
    "BattleMainCB2": 0x08011114,
    "HandleInputChooseAction": 0x0802E44C,
    "HandleChooseActionAfterDma3": 0x08032BA8,
    "HandleChooseMoveAfterDma3": 0x08032C60,
    "HandleInputChooseTarget": 0x0802E688,
    "HandleInputChooseMove": 0x0802EA24,
    "CB2_OverworldBasic": 0x080565BC,
    "CB2_Overworld": 0x080565C8,
    "CB2_PokeStorage": 0x0808CDAC,
    "CB2_BuyMenu": 0x0809ADCC,
    "CB2_NamingScreen": 0x0809FB58,
    "CB2_BeginEvolutionScene": 0x080CDD00,
    "CB2_EvolutionSceneLoadGraphics": 0x080CE0D0,
    "CB2_EvolutionSceneUpdate": 0x080CE6F8,
    "CB2_BagMenuFromStartMenu": 0x08107F08,
    "CB2_BagMenuFromBattle": 0x08107F1C,
    "CB2_BagMenuRun": 0x08107F30,
    "CB2_UpdatePartyMenu": 0x0811EBF0,
    "CB2_InitPartyMenu": 0x0811EC20,
    "CB2_PartyMenuUseItem": 0x08124CDC,
    "CB2_PartyMenuFromStartMenu": 0x08126F00,
    "CB2_PartyMenuFade": 0x08128434,
    "CB2_ShowPokemonSummaryScreen": 0x08122DC8,
    "CB2_ShowSummaryScreenToForgetMove": 0x08125E9C,
    "CB2_RunPokemonSummaryScreen": 0x08137F38,
    # ROM static data tables (0x08000000-stripped file offsets are addr - 0x08000000)
    "gSpeciesNames": 0x08245F2C,
    "gMoveNames": 0x082470E0,
    "gTypeEffectiveness": 0x0824F09C,
    "gBattleMoves": 0x08250C50,
    "gSpeciesInfo": 0x082547D0,
    "gExperienceTables": 0x08253B30,
    "gLevelUpLearnsets": 0x0825D804,
    "gEvolutionTable": 0x082597A4,
    "sTMHMLearnsets": 0x08252C14,
    "gItems": 0x083DAED4,
    "gRegionMapEntries": 0x083F1B58,
}

# SaveBlock1 & SaveBlock2 struct field offsets (pokefirered / pokeleafgreen)
SB1_POS_X = 0x0000
SB1_POS_Y = 0x0002
SB1_MAP_GROUP = 0x0004
SB1_MAP_NUM = 0x0005
SB1_MONEY = 0x0290
SB1_FLAGS = 0x0EE0
SB1_FLAGS_LEN = 0x120  # 288 bytes = 2304 flags (0x000..0x8FF)
SB1_VARS = 0x1000
SB1_VARS_LEN = 0x200   # 512 bytes = 256 u16 vars (0x4000..0x40FF)
SB1_RIVAL_NAME = 0x3A4C

SB2_PLAYER_NAME = 0x0000
SB2_ENCRYPTION_KEY = 0x0F20

# Key SaveBlock1 system flags (FRLG pokefirered/include/constants/flags.h)
FLAG_BADGE01_GET = 0x820
FLAG_SYS_POKEMON_GET = 0x828
FLAG_SYS_POKEDEX_GET = 0x829
FLAG_SYS_SAFARI_MODE = 0x82E
FLAG_SYS_USE_FLASH = 0x806
FLAG_SYS_USE_STRENGTH = 0x807
FLAG_SYS_B_DASH = 0x82F
FLAG_WORLD_MAP_PALLET_TOWN = 0x890

# Known Gen 3 FRLG badge names in bit order 0..7
BADGE_NAMES = (
    "Boulder",
    "Cascade",
    "Thunder",
    "Rainbow",
    "Soul",
    "Marsh",
    "Volcano",
    "Earth",
)

# Fly destination flags (FLAG_WORLD_MAP_PALLET_TOWN + idx)
FLY_TOWN_FLAGS = (
    ("PalletTown", 0x890),
    ("ViridianCity", 0x891),
    ("PewterCity", 0x892),
    ("CeruleanCity", 0x893),
    ("LavenderTown", 0x894),
    ("VermilionCity", 0x895),
    ("CeladonCity", 0x896),
    ("FuchsiaCity", 0x897),
    ("CinnabarIsland", 0x898),
    ("IndigoPlateau", 0x899),
    ("SaffronCity", 0x89A),
)

_SYM_LINE_RE = re.compile(r"^([0-9a-fA-F]{8})\s+\S+\s+\S+\s+\S+\s+(\S+)$")


class SymbolRegistry:
    """Loads BPGE Rev 1 addresses with optional runtime overrides from pokeleafgreen_rev1.sym."""

    def __init__(self, sym_path: Optional[Path] = None) -> None:
        self._addrs: Dict[str, int] = dict(DEFAULT_SYMBOLS)
        # A .sym file can contain several local symbols with the same name (the stock
        # pokeleafgreen_rev1.sym has FOUR HandleInputChooseAction entries; the last one is
        # a 10-byte stub). Keep every occurrence so function-pointer comparisons can match
        # any of them instead of silently comparing against the wrong duplicate.
        self._addrs_all: Dict[str, Set[int]] = {}
        for n, a in self._addrs.items():
            self._addrs_all.setdefault(n, set()).add(int(a))
        self.loaded_from_sym: bool = False
        if sym_path is not None and sym_path.exists():
            self.load_sym_file(sym_path)

    def load_sym_file(self, sym_path: Path) -> int:
        """Parse an arm-none-eabi / pokefirered .sym file and update known addresses."""
        count = 0
        for raw_line in sym_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue
            m = _SYM_LINE_RE.match(line)
            if m:
                addr = int(m.group(1), 16)
                name = m.group(2)
                # Strip Thumb bit for ROM function symbols
                if 0x08000000 <= addr < 0x0A000000:
                    addr &= ~1
                self._addrs[name] = addr
                self._addrs_all.setdefault(name, set()).add(addr)
                count += 1
            else:
                parts = line.split()
                if len(parts) >= 2 and len(parts[0]) == 8:
                    try:
                        addr = int(parts[0], 16)
                    except ValueError:
                        continue
                    name = parts[-1]
                    if 0x08000000 <= addr < 0x0A000000:
                        addr &= ~1
                    self._addrs[name] = addr
                    self._addrs_all.setdefault(name, set()).add(addr)
                    count += 1
        if count > 0:
            self.loaded_from_sym = True
        return count

    def addr(self, name: str) -> int:
        return self._addrs[name]

    def addrs(self, name: str) -> Set[int]:
        """All addresses seen for `name` (duplicates in the .sym file included)."""
        out = set(self._addrs_all.get(name, set()))
        if name in self._addrs:
            out.add(self._addrs[name])
        return out

    def get(self, name: str, default: int = 0) -> int:
        return self._addrs.get(name, default)

    def rom_offset(self, name: str) -> int:
        a = self._addrs.get(name, 0)
        return (a - 0x08000000) if a >= 0x08000000 else a

    def evolution_cb2s(self) -> Set[int]:
        return {
            self.addr("CB2_BeginEvolutionScene"),
            self.addr("CB2_EvolutionSceneLoadGraphics"),
            self.addr("CB2_EvolutionSceneUpdate"),
        }

    def party_menu_cb2s(self) -> Set[int]:
        return {
            self.addr("CB2_UpdatePartyMenu"),
            self.addr("CB2_InitPartyMenu"),
            self.addr("CB2_PartyMenuUseItem"),
            self.addr("CB2_PartyMenuFromStartMenu"),
            self.addr("CB2_PartyMenuFade"),
        }

    def bag_menu_cb2s(self) -> Set[int]:
        return {
            self.addr("CB2_BagMenuFromStartMenu"),
            self.addr("CB2_BagMenuFromBattle"),
            self.addr("CB2_BagMenuRun"),
        }

    def summary_screen_cb2s(self) -> Set[int]:
        return {
            self.addr("CB2_ShowPokemonSummaryScreen"),
            self.addr("CB2_ShowSummaryScreenToForgetMove"),
            self.addr("CB2_RunPokemonSummaryScreen"),
        }
