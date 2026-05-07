"""
src/collect.py
--------------
Chess.com PubAPI data collection pipeline.

Responsibilities:
    - Seed usernames from country endpoints and/or club rosters
    - Filter players by rapid rating range (400–1800)
    - Pull monthly rapid game archives per player
    - Parse PGN headers for opening, result, date, Elo
    - Save raw data incrementally to parquet

Usage:
    Run directly:
        python src/collect.py

    Or import functions into 01_data_collection.ipynb
"""

import time
import logging
import requests
import chess.pgn
import pandas as pd
import io
import os
from tqdm import tqdm
from datetime import datetime
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Rating filter — adjust ceiling as needed
ELO_MIN = 400
ELO_MAX = 1800

# Time control filter
TIME_CLASS = "rapid"

# Throttle — seconds between requests (be a good citizen)
REQUEST_DELAY = 1.0

# Minimum games required to include a player (noisy otherwise)
MIN_GAMES = 20

# ISO country codes to seed usernames from — expand as needed
SEED_COUNTRIES = ["US", "DE", "GB", "FR", "IN", "BR", "RU"]

# How many months of archives to pull per player
MONTHS_TO_PULL = 6

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── HTTP helper ───────────────────────────────────────────────────────────────

HEADERS = {"User-Agent": "chess-analytics-portfolio / github.com/carlharper / research project"}

def _get(url: str, retries: int = 3) -> dict | list | None:
    """
    Make a throttled GET request to the Chess.com PubAPI.
    Retries on 429 (rate limited) or 5xx errors.
    Returns parsed JSON or None on failure.
    """
    for attempt in range(retries):
        try:
            time.sleep(REQUEST_DELAY)
            response = requests.get(url, headers=HEADERS, timeout=10)

            if response.status_code == 200:
                return response.json()

            elif response.status_code == 429:
                wait = 10 * (attempt + 1)
                log.warning(f"Rate limited. Waiting {wait}s before retry {attempt+1}/{retries}")
                time.sleep(wait)

            elif response.status_code == 404:
                log.debug(f"404 Not Found: {url}")
                return None

            else:
                log.warning(f"HTTP {response.status_code} for {url}")
                time.sleep(5)

        except requests.RequestException as e:
            log.error(f"Request error: {e}")
            time.sleep(5)

    log.error(f"Failed after {retries} retries: {url}")
    return None


# ── Username seeding ──────────────────────────────────────────────────────────

def get_usernames_by_country(country_iso: str) -> list[str]:
    """
    Fetch all Chess.com usernames who list a given country.
    country_iso: 2-letter ISO 3166 code, e.g. 'DE', 'US'
    Returns list of usernames.
    """
    url = f"https://api.chess.com/pub/country/{country_iso}/players"
    data = _get(url)
    if data and "players" in data:
        log.info(f"  {country_iso}: {len(data['players'])} usernames found")
        return data["players"]
    return []


def get_usernames_by_club(club_slug: str) -> list[str]:
    """
    Fetch usernames from a Chess.com club roster.
    club_slug: the club identifier from the URL, e.g. 'chess-com-developer-community'
    Returns list of usernames.
    """
    url = f"https://api.chess.com/pub/club/{club_slug}/members"
    data = _get(url)
    if not data:
        return []
    usernames = []
    for tier in ["weekly", "monthly", "all_time"]:
        members = data.get("members", {}).get(tier, [])
        usernames.extend([m["username"] for m in members])
    log.info(f"  Club '{club_slug}': {len(usernames)} usernames found")
    return list(set(usernames))


def seed_usernames(
    countries: list[str] = SEED_COUNTRIES,
    max_per_country: int = 5000,
) -> list[str]:
    """
    Collect a large pool of usernames from multiple country endpoints.
    Deduplicates across countries.
    Returns combined list of usernames.
    """
    log.info("Seeding usernames from country endpoints...")
    all_usernames = set()

    for code in countries:
        usernames = get_usernames_by_country(code)
        sample = usernames[:max_per_country]
        all_usernames.update(sample)
        log.info(f"  Running total: {len(all_usernames)} unique usernames")

    result = list(all_usernames)
    log.info(f"Seed complete: {len(result)} total unique usernames")
    return result


# ── Player filtering ──────────────────────────────────────────────────────────

def get_player_rapid_rating(username: str) -> int | None:
    """
    Fetch a player's current rapid rating from Chess.com.
    Returns integer rating or None if unavailable.
    """
    url = f"https://api.chess.com/pub/player/{username}/stats"
    data = _get(url)
    if not data:
        return None
    try:
        return data["chess_rapid"]["last"]["rating"]
    except (KeyError, TypeError):
        return None


def filter_players_by_rating(
    usernames: list[str],
    elo_min: int = ELO_MIN,
    elo_max: int = ELO_MAX,
    save_path: Path = RAW_DIR / "filtered_usernames.parquet",
) -> pd.DataFrame:
    """
    Filter a list of usernames to those with rapid rating in [elo_min, elo_max].
    Saves and returns a DataFrame with username and rapid_rating columns.

    Note: This makes one API call per username — run overnight for large lists.
    """
    log.info(f"Filtering {len(usernames)} usernames by rapid rating {elo_min}–{elo_max}...")
    records = []

    for username in tqdm(usernames, desc="Fetching ratings"):
        rating = get_player_rapid_rating(username)
        if rating is not None and elo_min <= rating <= elo_max:
            records.append({"username": username, "rapid_rating": rating})

    df = pd.DataFrame(records)
    df.to_parquet(save_path, index=False)
    log.info(f"Filtered to {len(df)} players. Saved to {save_path}")
    return df


# ── Game archive collection ───────────────────────────────────────────────────

def get_archive_urls(username: str) -> list[str]:
    """
    Fetch list of monthly archive URLs for a player.
    Returns list of URLs, most recent last.
    """
    url = f"https://api.chess.com/pub/player/{username}/games/archives"
    data = _get(url)
    if data and "archives" in data:
        return data["archives"]
    return []


def parse_pgn_headers(pgn_string: str) -> dict:
    """
    Parse a PGN string and extract key headers for analysis.
    Returns dict with opening, result, player info, date, move count.
    """
    try:
        game = chess.pgn.read_game(io.StringIO(pgn_string))
        if game is None:
            return {}

        headers = game.headers

        # Count moves
        moves = sum(1 for _ in game.mainline_moves())

        return {
            "white":          headers.get("White", None),
            "black":          headers.get("Black", None),
            "white_elo":      _safe_int(headers.get("WhiteElo")),
            "black_elo":      _safe_int(headers.get("BlackElo")),
            "result":         headers.get("Result", None),
            "date":           headers.get("Date", None),
            "eco":            headers.get("ECO", None),          # e.g. "B90"
            "opening":        headers.get("Opening", None),      # full name
            "time_control":   headers.get("TimeControl", None),
            "termination":    headers.get("Termination", None),
            "num_moves":      moves,
        }
    except Exception as e:
        log.debug(f"PGN parse error: {e}")
        return {}


def _safe_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def collect_games_for_player(
    username: str,
    months: int = MONTHS_TO_PULL,
    time_class: str = TIME_CLASS,
) -> list[dict]:
    """
    Collect rapid games for a single player across their most recent N months.
    Returns list of game record dicts.
    """
    archive_urls = get_archive_urls(username)
    if not archive_urls:
        return []

    # Take most recent N months
    recent_archives = archive_urls[-months:]
    games = []

    for archive_url in recent_archives:
        data = _get(archive_url)
        if not data or "games" not in data:
            continue

        for game in data["games"]:
            # Filter to desired time class
            if game.get("time_class") != time_class:
                continue

            pgn = game.get("pgn", "")
            if not pgn:
                continue

            parsed = parse_pgn_headers(pgn)
            if not parsed:
                continue

            # Add metadata from the API response (more reliable than PGN headers)
            parsed["username"]      = username
            parsed["end_time"]      = game.get("end_time")       # Unix timestamp
            parsed["rated"]         = game.get("rated", True)
            parsed["time_class"]    = game.get("time_class")
            parsed["url"]           = game.get("url")

            games.append(parsed)

    return games


# ── Batch collection ──────────────────────────────────────────────────────────

def collect_all_games(
    usernames: list[str],
    months: int = MONTHS_TO_PULL,
    min_games: int = MIN_GAMES,
    save_path: Path = RAW_DIR / "games_raw.parquet",
    checkpoint_every: int = 500,
) -> pd.DataFrame:
    """
    Collect rapid games for all players in the username list.
    Saves incrementally every `checkpoint_every` players to avoid data loss.
    Filters out players with fewer than `min_games` games.
    Returns full DataFrame.

    Args:
        usernames:         list of Chess.com usernames
        months:            how many months of archives to pull per player
        min_games:         minimum games required to include a player
        save_path:         output parquet path
        checkpoint_every:  save progress every N players
    """
    log.info(f"Starting game collection for {len(usernames)} players...")
    all_games = []
    players_processed = 0

    for username in tqdm(usernames, desc="Collecting games"):
        games = collect_games_for_player(username, months=months)

        if len(games) >= min_games:
            all_games.extend(games)

        players_processed += 1

        # Checkpoint save
        if players_processed % checkpoint_every == 0:
            _checkpoint_save(all_games, save_path, players_processed)

    # Final save
    df = pd.DataFrame(all_games)
    df.to_parquet(save_path, index=False)
    log.info(f"Collection complete. {len(df)} games from {df['username'].nunique()} players saved to {save_path}")
    return df


def _checkpoint_save(games: list[dict], path: Path, n: int):
    """Save intermediate results during long collection runs."""
    if games:
        df = pd.DataFrame(games)
        checkpoint_path = path.parent / f"checkpoint_{n}_{path.name}"
        df.to_parquet(checkpoint_path, index=False)
        log.info(f"  Checkpoint saved: {len(df)} games at player {n}")


# ── Player-level summary ──────────────────────────────────────────────────────

def build_player_profiles(
    games_df: pd.DataFrame,
    save_path: Path = RAW_DIR / "player_profiles_raw.parquet",
) -> pd.DataFrame:
    """
    Aggregate game-level data into player-level features.
    This produces the main analytical unit for the ML and regression phases.

    Features computed per player:
        - start_rating, end_rating, elo_change
        - days_active (first game to last game)
        - total_games, games_per_day
        - top_opening (modal opening)
        - opening_consistency_pct (% of games using top opening)
        - n_distinct_openings
        - avg_session_size (games per day when they play)
        - win_rate, draw_rate, loss_rate

    Returns player-level DataFrame.
    """
    log.info("Building player profiles from game data...")

    # Parse timestamps
    games_df = games_df.copy()
    games_df["end_datetime"] = pd.to_datetime(games_df["end_time"], unit="s", utc=True)
    games_df["date_only"] = games_df["end_datetime"].dt.date

    records = []

    for username, group in tqdm(games_df.groupby("username"), desc="Building profiles"):
        group = group.sort_values("end_datetime")

        # Determine which color this player was
        group["player_elo"] = group.apply(
            lambda r: r["white_elo"] if r["white"] == username else r["black_elo"], axis=1
        )
        group["opponent_elo"] = group.apply(
            lambda r: r["black_elo"] if r["white"] == username else r["white_elo"], axis=1
        )
        group["player_result"] = group.apply(
            lambda r: _parse_result(r["result"], r["white"] == username), axis=1
        )

        # Rating trajectory
        valid_elos = group["player_elo"].dropna()
        start_rating = valid_elos.iloc[0] if len(valid_elos) > 0 else None
        end_rating   = valid_elos.iloc[-1] if len(valid_elos) > 0 else None
        elo_change   = (end_rating - start_rating) if (start_rating and end_rating) else None

        # Activity features
        first_game = group["end_datetime"].min()
        last_game  = group["end_datetime"].max()
        days_active = max((last_game - first_game).days, 1)
        total_games = len(group)
        games_per_day = total_games / days_active

        # Session size (games per active day)
        daily_counts = group.groupby("date_only").size()
        avg_session_size = daily_counts.mean()

        # Opening features
        openings = group["opening"].dropna()
        top_opening = openings.mode().iloc[0] if len(openings) > 0 else None
        opening_consistency = (openings == top_opening).mean() if top_opening else None
        n_distinct_openings = openings.nunique()

        # ECO family (first letter of ECO code — broad opening category)
        ecos = group["eco"].dropna()
        top_eco_family = ecos.str[0].mode().iloc[0] if len(ecos) > 0 else None

        # Outcome rates
        results = group["player_result"].dropna()
        win_rate  = (results == "win").mean()
        draw_rate = (results == "draw").mean()
        loss_rate = (results == "loss").mean()

        records.append({
            "username":               username,
            "start_rating":           start_rating,
            "end_rating":             end_rating,
            "elo_change":             elo_change,
            "first_game":             first_game,
            "last_game":              last_game,
            "days_active":            days_active,
            "total_games":            total_games,
            "games_per_day":          round(games_per_day, 4),
            "avg_session_size":       round(avg_session_size, 4),
            "top_opening":            top_opening,
            "top_eco_family":         top_eco_family,
            "opening_consistency_pct": round(opening_consistency, 4) if opening_consistency else None,
            "n_distinct_openings":    n_distinct_openings,
            "win_rate":               round(win_rate, 4),
            "draw_rate":              round(draw_rate, 4),
            "loss_rate":              round(loss_rate, 4),
            "avg_opponent_elo":       round(group["opponent_elo"].mean(), 1),
            "avg_game_length":        round(group["num_moves"].mean(), 1),
        })

    df = pd.DataFrame(records)
    df.to_parquet(save_path, index=False)
    log.info(f"Player profiles built: {len(df)} players saved to {save_path}")
    return df


def _parse_result(result_string: str, is_white: bool) -> str | None:
    """
    Convert PGN result string ('1-0', '0-1', '1/2-1/2') to
    win/loss/draw from the perspective of the given player.
    """
    if result_string == "1/2-1/2":
        return "draw"
    elif result_string == "1-0":
        return "win" if is_white else "loss"
    elif result_string == "0-1":
        return "loss" if is_white else "win"
    return None


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Step 1: Seed usernames from country endpoints
    usernames = seed_usernames(countries=SEED_COUNTRIES, max_per_country=5000)

    # Step 2: Filter by rapid rating
    filtered_df = filter_players_by_rating(usernames)
    filtered_usernames = filtered_df["username"].tolist()

    # Step 3: Collect games
    games_df = collect_all_games(filtered_usernames)

    # Step 4: Build player profiles
    profiles_df = build_player_profiles(games_df)

    log.info("Pipeline complete.")
    log.info(f"  Games collected:    {len(games_df):,}")
    log.info(f"  Players profiled:   {len(profiles_df):,}")
