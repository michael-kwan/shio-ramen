"""Feature definitions and kimarite category mappings."""

# Kimarite grouped into broad style categories
KIMARITE_CATEGORIES = {
    "push": [
        "oshidashi", "oshitaoshi", "tsukidashi", "tsukitaoshi",
        "hatakikomi", "hikiotoshi", "tsukiotoshi",
    ],
    "throw": [
        "uwatenage", "shitatenage", "sukuinage", "kotenage",
        "kubinage", "kakenage",
    ],
    "belt": [
        "yorikiri", "yoritaoshi", "uwatedashinage", "shitatedashinage",
        "uwatehineri", "shitatehineri", "tsuridashi", "tsuriotoshi",
        "abisetaoshi",
    ],
    "leg": [
        "ketaguri", "kekaeshi", "ashitori", "sotogake",
        "uchigake", "kawazugake", "watashikomi",
    ],
    "other": [
        "okuridashi", "okuritaoshi", "okurinage",
        "oshitaoshi", "isamiashi", "fumidashi",
    ],
}

# Flatten to lookup: kimarite -> category
KIMARITE_TO_CATEGORY: dict[str, str] = {}
for cat, techniques in KIMARITE_CATEGORIES.items():
    for t in techniques:
        KIMARITE_TO_CATEGORY[t] = cat

STYLE_CATEGORIES = list(KIMARITE_CATEGORIES.keys())

# Top 10 most common kimarite for distribution features
TOP_KIMARITE = [
    "yorikiri", "oshidashi", "hatakikomi", "uwatenage",
    "oshitaoshi", "shitatenage", "tsukidashi", "hikiotoshi",
    "kotenage", "sukuinage",
]

# Static features per rikishi
STATIC_FEATURES = [
    "height", "weight", "age",
    "rank_value", "rank_change",
    "career_win_rate", "division_win_rate",
    "experience_years",  # years since first recorded match
    "elo",               # ELO rating
]

# Rolling features per rikishi
ROLLING_FEATURES = [
    "last_1_basho_wr", "last_3_basho_wr", "last_6_basho_wr",
    "current_basho_wr",
    "win_streak", "loss_streak",
    "days_since_last_match",
    "kyujo_rate_6",  # fraction of last 6 basho with kyujo (0 bouts or incomplete)
    "day_of_basho",  # normalized day (1-15) / 15
]

# Kimarite features per rikishi
KIMARITE_FEATURES = (
    [f"win_kimarite_{k}" for k in TOP_KIMARITE]
    + [f"loss_kimarite_{k}" for k in TOP_KIMARITE]
    + [f"style_{cat}" for cat in STYLE_CATEGORIES]
)

# All per-rikishi features
RIKISHI_FEATURES = STATIC_FEATURES + ROLLING_FEATURES + KIMARITE_FEATURES

# Matchup features (absolute, not differenced)
MATCHUP_FEATURES = [
    "h2h_win_rate",
    "h2h_total_bouts",
    "rank_diff",
    "weight_diff",
    "height_diff",
    "age_diff",
    "style_push_diff",
    "style_belt_diff",
    "elo_diff",
    "east_side",  # 1.0 if east rikishi is the "A" rikishi, encodes side advantage
]

# Total bout feature vector = differenced rikishi features + matchup features
BOUT_FEATURE_NAMES = (
    [f"diff_{f}" for f in RIKISHI_FEATURES] + MATCHUP_FEATURES
)

# --- Per-step sequence features for RNN ---
# Each step represents one past bout from a rikishi's perspective.
# These are deliberately different from the flat features — they capture
# *what happened* in each bout so the RNN can learn temporal patterns.
SEQUENCE_STEP_FEATURES = [
    "won",                   # 1 if this rikishi won, 0 otherwise
    "own_rank_value",        # rikishi's rank at the time
    "opp_rank_value",        # opponent's rank at the time
    "rank_advantage",        # own_rank - opp_rank (negative = higher ranked)
    "weight_diff",           # own weight - opponent weight
    "height_diff",           # own height - opponent height
    "age_diff",              # own age - opponent age
    "day_in_basho",          # day number (1-15), normalized
    "days_since_prev",       # days since previous bout (injury/rest proxy)
    "basho_wr_so_far",       # running win rate in current basho before this bout
    "career_wr_so_far",      # cumulative career win rate before this bout
    # Kimarite style category of this bout (one-hot, 5 dims)
    "kim_push", "kim_throw", "kim_belt", "kim_leg", "kim_other",
]
SEQ_STEP_DIM = len(SEQUENCE_STEP_FEATURES)  # 16

# --- Rank value remapping ---
# The API rankValue has uneven spacing: Yokozuna=101, Ozeki=201, Sekiwake=301,
# Komusubi=401, Maegashira 1=501, M2=502, etc. This means Yokozuna→Ozeki
# (100 units) looks like the same gap as M1→Juryo (100 units), but in reality
# sanyaku ranks are much closer in skill. This mapping creates a more linear
# competitive scale.
RANK_TIER_MAP = {
    1: 1,    # Yokozuna   → 1
    2: 3,    # Ozeki      → 3
    3: 5,    # Sekiwake   → 5
    4: 7,    # Komusubi   → 7
    5: 9,    # Maegashira → 9+ (M1=9, M2=10, M3=11, ...)
    6: 26,   # Juryo      → 26+ (J1=26, J2=27, ...)
}


def remap_rank_value(rank_value: float) -> float:
    """Convert API rankValue to a more linear competitive scale.

    Input:  101=Y1, 201=O1, 301=S1, 401=K1, 501=M1, 502=M2, ..., 601=J1
    Output: 1=Y1, 2=Y2, 3=O1, 4=O2, 5=S1, 6=S2, 7=K1, 8=K2, 9=M1, 10=M2, ...
    """
    rv = int(rank_value)
    tier = rv // 100       # 1=Y, 2=O, 3=S, 4=K, 5=M, 6=J
    within = rv % 100 - 1  # 0-indexed position within tier

    base = RANK_TIER_MAP.get(tier, 40)
    return float(base + within)
