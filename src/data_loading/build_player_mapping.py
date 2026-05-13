import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project_paths import RAW_DATA_DIR, PROCESSED_DIR, ensure_parent


MATCH_INFO_FILES = {
    "Bayern_Hamburg": "MatchInformations_Bayern_Hamburg.xml",
    "Dortmund_Stuttgart": "MatchInformations_Dortmund_Stuttgart.xml",
    "Frankfurt_Bayern": "MatchInformations_Frankfurt_Bayern.xml",
    "Frankfurt_Union": "MatchInformations_Frankfurt_Union.xml",
    "Union_Bayern": "MatchInformations_Union_Bayern.xml",
}


def parse_match_info(match_name: str) -> dict:
    path = RAW_DATA_DIR / "Match_Data" / MATCH_INFO_FILES[match_name]

    if not path.exists():
        raise FileNotFoundError(f"Missing match information file: {path}")

    tree = ET.parse(path)
    root = tree.getroot()

    players = {}

    for team in root.iter("Team"):
        team_id = team.attrib.get("TeamId")
        team_short = team.attrib.get("ShortName")

        for player in team.iter("Player"):
            person_id = player.attrib.get("PersonId")

            players[person_id] = {
                "jersey_number": int(player.attrib.get("ShirtNumber", -1)),
                "team_id": team_id,
                "team_short": team_short,
                "name": player.attrib.get("Shortname"),
                "position": player.attrib.get("PlayingPosition"),
            }

    return players


def main() -> None:
    all_mappings = {}

    print("\n=======================================================")
    print("BUILD PLAYER MAPPING")
    print("=======================================================")
    print(f"Raw data:   {RAW_DATA_DIR}")
    print(f"Output dir: {PROCESSED_DIR}")

    for match_name in MATCH_INFO_FILES:
        mapping = parse_match_info(match_name)
        all_mappings[match_name] = mapping

        goalkeepers = {
            person_id: player
            for person_id, player in mapping.items()
            if player["position"] == "TW"
        }

        print(f"\n{match_name} goalkeepers:")
        for person_id, player in goalkeepers.items():
            print(
                f"  {person_id} -> #{player['jersey_number']} "
                f"{player['name']} ({player['team_short']})"
            )

    output_path = PROCESSED_DIR / "player_mapping.json"
    ensure_parent(output_path)

    with open(output_path, "w") as f:
        json.dump(all_mappings, f, indent=2, ensure_ascii=False)

    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
