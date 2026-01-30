"""Feature engineering pipeline. Builds feature vectors for each bout."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.features.schema import (
    BOUT_FEATURE_NAMES,
    KIMARITE_TO_CATEGORY,
    MATCHUP_FEATURES,
    RIKISHI_FEATURES,
    SEQ_STEP_DIM,
    STYLE_CATEGORIES,
    TOP_KIMARITE,
    remap_rank_value,
)


def _parse_basho_date(basho_id: str) -> datetime:
    """Convert basho ID like '202301' to approximate start date."""
    year = int(basho_id[:4])
    month = int(basho_id[4:6])
    return datetime(year, month, 10)


def _days_between(d1: datetime, d2: datetime) -> int:
    return abs((d1 - d2).days)


class _BoutRecord:
    """Compact record of a single bout from one rikishi's perspective."""

    __slots__ = (
        "won", "own_rank", "opp_rank", "weight_diff", "height_diff",
        "age_diff", "day", "basho_id", "kimarite_cat",
        "basho_wr_before", "career_wr_before", "match_date",
    )

    def __init__(
        self, won, own_rank, opp_rank, weight_diff, height_diff,
        age_diff, day, basho_id, kimarite_cat,
        basho_wr_before, career_wr_before, match_date,
    ):
        self.won = won
        self.own_rank = own_rank
        self.opp_rank = opp_rank
        self.weight_diff = weight_diff
        self.height_diff = height_diff
        self.age_diff = age_diff
        self.day = day
        self.basho_id = basho_id
        self.kimarite_cat = kimarite_cat
        self.basho_wr_before = basho_wr_before
        self.career_wr_before = career_wr_before
        self.match_date = match_date


class _RikishiAccum:
    """Incremental per-rikishi statistics accumulator."""

    __slots__ = (
        "total_wins", "total_matches",
        "div_wins", "div_matches",
        "basho_records",  # basho_id -> (wins, total)
        "current_basho_id", "current_basho_day_wins", "current_basho_day_total",
        "recent_results",  # deque of booleans (most recent first)
        "last_basho_id",
        "win_kimarite", "loss_kimarite", "style_counter",
        "bout_history",  # list of _BoutRecord for sequence building
        "first_match_date",  # for experience calculation
        "elo",  # ELO rating
    )

    def __init__(self):
        self.total_wins = 0
        self.total_matches = 0
        self.div_wins = 0
        self.div_matches = 0
        self.basho_records: dict[str, list] = {}  # basho_id -> [wins, total]
        self.current_basho_id = ""
        self.current_basho_day_wins = 0
        self.current_basho_day_total = 0
        self.recent_results: deque = deque(maxlen=50)
        self.last_basho_id = ""
        self.win_kimarite: Counter = Counter()
        self.loss_kimarite: Counter = Counter()
        self.style_counter: Counter = Counter()
        self.bout_history: list[_BoutRecord] = []
        self.first_match_date: datetime | None = None
        self.elo: float = 1500.0

    def record_match(self, won: bool, basho_id: str, day: int, division: str, kimarite: str, match_date: datetime | None = None):
        if match_date is not None and self.first_match_date is None:
            self.first_match_date = match_date
        self.total_matches += 1
        if won:
            self.total_wins += 1
        if division == "Makuuchi":
            self.div_matches += 1
            if won:
                self.div_wins += 1

        if basho_id not in self.basho_records:
            self.basho_records[basho_id] = [0, 0]
        self.basho_records[basho_id][1] += 1
        if won:
            self.basho_records[basho_id][0] += 1

        self.recent_results.appendleft(won)
        self.last_basho_id = basho_id

        if won:
            self.win_kimarite[kimarite] += 1
        else:
            self.loss_kimarite[kimarite] += 1
        cat = KIMARITE_TO_CATEGORY.get(kimarite, "other")
        self.style_counter[cat] += 1


class _H2HAccum:
    """Incremental head-to-head accumulator."""

    __slots__ = ("wins_a", "total")

    def __init__(self):
        self.wins_a = 0
        self.total = 0


class FeatureBuilder:
    """Builds feature vectors from raw API data.

    Usage:
        builder = FeatureBuilder()
        builder.load_rikishi_profiles(profiles_dict)
        builder.load_matches(all_matches)
        builder.load_banzuke(banzuke_dict)
        df = builder.build_bout_features()
    """

    def __init__(self):
        self.profiles: dict[int, dict] = {}
        self.matches: list[dict] = []
        self.banzuke: dict[str, dict[int, dict]] = {}

    def load_rikishi_profiles(self, profiles: dict[int, dict]):
        self.profiles = profiles

    def load_matches(self, matches: list[dict]):
        self.matches = sorted(matches, key=lambda m: (m.get("bashoId", ""), m.get("day", 0)))

    def load_banzuke(self, banzuke: dict[str, dict[int, dict]]):
        self.banzuke = banzuke

    def _get_age(self, rikishi_id: int, match_date: datetime) -> float:
        prof = self.profiles.get(rikishi_id, {})
        bd = prof.get("birthDate")
        if not bd:
            return 28.0
        try:
            birth = datetime.fromisoformat(bd.replace("Z", "+00:00")).replace(tzinfo=None)
            return (match_date - birth).days / 365.25
        except Exception:
            return 28.0

    def _get_rank_value(self, rikishi_id: int, basho_id: str) -> float:
        entry = self.banzuke.get(basho_id, {}).get(rikishi_id, {})
        raw = float(entry.get("rankValue", 50))
        return remap_rank_value(raw)

    def _get_rank_change(self, rikishi_id: int, basho_id: str, basho_list: list[str], basho_idx: dict[str, int]) -> float:
        idx = basho_idx.get(basho_id, -1)
        if idx <= 0:
            return 0.0
        prev = basho_list[idx - 1]
        return self._get_rank_value(rikishi_id, basho_id) - self._get_rank_value(rikishi_id, prev)

    def _features_from_accum(
        self,
        rikishi_id: int,
        accum: _RikishiAccum,
        match_date: datetime,
        basho_id: str,
        day: int,
        basho_list: list[str],
        basho_idx: dict[str, int],
    ) -> np.ndarray:
        prof = self.profiles.get(rikishi_id, {})

        height = float(prof.get("height", 180))
        weight = float(prof.get("weight", 140))
        age = self._get_age(rikishi_id, match_date)
        rank_value = self._get_rank_value(rikishi_id, basho_id)
        rank_change = self._get_rank_change(rikishi_id, basho_id, basho_list, basho_idx)

        career_wr = accum.total_wins / accum.total_matches if accum.total_matches else 0.5
        div_wr = accum.div_wins / accum.div_matches if accum.div_matches else 0.5

        # Experience: years since first match
        if accum.first_match_date is not None:
            experience_years = (match_date - accum.first_match_date).days / 365.25
        else:
            experience_years = 0.0

        elo = accum.elo

        # Rolling basho win rates
        bi = basho_idx.get(basho_id, 0)

        def _basho_wr(n: int) -> float:
            start = max(0, bi - n)
            wins = total = 0
            for j in range(start, bi):
                rec = accum.basho_records.get(basho_list[j])
                if rec:
                    wins += rec[0]
                    total += rec[1]
            return wins / total if total else 0.5

        last_1 = _basho_wr(1)
        last_3 = _basho_wr(3)
        last_6 = _basho_wr(6)

        # Current basho record before this day
        cur_rec = accum.basho_records.get(basho_id)
        # We need to track within-basho day-level, but the accum records all days.
        # For simplicity, use the full basho record accumulated so far (which only
        # includes matches already processed, i.e., before this bout).
        if cur_rec and cur_rec[1] > 0:
            current_basho_wr = cur_rec[0] / cur_rec[1]
        else:
            current_basho_wr = 0.5

        # Streaks
        win_streak = 0
        for r in accum.recent_results:
            if r:
                win_streak += 1
            else:
                break
        loss_streak = 0
        for r in accum.recent_results:
            if not r:
                loss_streak += 1
            else:
                break

        # Days since last match
        if accum.last_basho_id:
            last_date = _parse_basho_date(accum.last_basho_id)
            days_since = float(_days_between(match_date, last_date))
        else:
            days_since = 365.0

        # Kyujo rate: fraction of last 6 basho where rikishi was absent or incomplete
        kyujo_count = 0
        kyujo_window = 6
        start_bi = max(0, bi - kyujo_window)
        for j in range(start_bi, bi):
            rec = accum.basho_records.get(basho_list[j])
            if rec is None or rec[1] == 0:
                kyujo_count += 1
        kyujo_rate = kyujo_count / kyujo_window if bi > 0 else 0.0

        # Kimarite features
        total_k = sum(accum.win_kimarite.values()) or 1
        total_lk = sum(accum.loss_kimarite.values()) or 1
        total_style = sum(accum.style_counter.values()) or 1

        win_k_feats = [accum.win_kimarite.get(k, 0) / total_k for k in TOP_KIMARITE]
        loss_k_feats = [accum.loss_kimarite.get(k, 0) / total_lk for k in TOP_KIMARITE]
        style_feats = [accum.style_counter.get(cat, 0) / total_style for cat in STYLE_CATEGORIES]

        day_of_basho = day / 15.0

        features = [
            height, weight, age,
            rank_value, rank_change,
            career_wr, div_wr,
            experience_years, elo,
            last_1, last_3, last_6,
            current_basho_wr,
            float(win_streak), float(loss_streak),
            days_since,
            kyujo_rate,
            day_of_basho,
        ] + win_k_feats + loss_k_feats + style_feats

        return np.array(features, dtype=np.float32)

    def build_bout_features(self) -> pd.DataFrame:
        """Build feature DataFrame for all matches using incremental accumulators."""
        basho_ids = sorted(set(m.get("bashoId", "") for m in self.matches))
        basho_idx = {b: i for i, b in enumerate(basho_ids)}

        accums: dict[int, _RikishiAccum] = defaultdict(_RikishiAccum)
        h2h_accums: dict[tuple[int, int], _H2HAccum] = defaultdict(_H2HAccum)

        rows = []
        total = len(self.matches)
        for i, match in enumerate(self.matches):
            if i % 5000 == 0:
                print(f"  Processing match {i}/{total}...")

            basho_id = match.get("bashoId", "")
            day = match.get("day", 1)
            east_id = match.get("eastId")
            west_id = match.get("westId")
            winner_id = match.get("winnerId")
            kimarite = match.get("kimarite", "")
            division = match.get("division", "")

            if not all([east_id, west_id, winner_id]):
                continue

            match_date = _parse_basho_date(basho_id) + timedelta(days=day - 1)

            # Compute features BEFORE recording this match
            feats_a = self._features_from_accum(east_id, accums[east_id], match_date, basho_id, day, basho_ids, basho_idx)
            feats_b = self._features_from_accum(west_id, accums[west_id], match_date, basho_id, day, basho_ids, basho_idx)

            diff = feats_a - feats_b

            # Head-to-head (use canonical key)
            h2h_key = (min(east_id, west_id), max(east_id, west_id))
            h2h = h2h_accums[h2h_key]
            h2h_wr = h2h.wins_a / h2h.total if h2h.total else 0.5
            # If east_id is not the canonical "a", flip
            if east_id != h2h_key[0]:
                h2h_wr = 1.0 - h2h_wr

            prof_a = self.profiles.get(east_id, {})
            prof_b = self.profiles.get(west_id, {})
            rank_diff = float(feats_a[3] - feats_b[3])
            weight_diff = float(prof_a.get("weight", 140)) - float(prof_b.get("weight", 140))
            height_diff = float(prof_a.get("height", 180)) - float(prof_b.get("height", 180))
            age_diff = float(feats_a[2] - feats_b[2])

            n_rf = len(RIKISHI_FEATURES)
            push_idx = n_rf - len(STYLE_CATEGORIES)
            belt_idx = push_idx + 2
            style_push_diff = float(feats_a[push_idx] - feats_b[push_idx])
            style_belt_diff = float(feats_a[belt_idx] - feats_b[belt_idx])

            elo_diff = float(feats_a[8] - feats_b[8])  # elo index in STATIC_FEATURES

            matchup = np.array([
                h2h_wr, float(h2h.total), rank_diff, weight_diff,
                height_diff, age_diff, style_push_diff, style_belt_diff,
                elo_diff, 1.0,  # east_side: A is always east in training
            ], dtype=np.float32)

            bout_vec = np.concatenate([diff, matchup])
            label = 1.0 if winner_id == east_id else 0.0

            row = dict(zip(BOUT_FEATURE_NAMES, bout_vec))
            row["label"] = label
            row["bashoId"] = basho_id
            row["day"] = day
            row["eastId"] = east_id
            row["westId"] = west_id
            row["winnerId"] = winner_id
            rows.append(row)

            # NOW record this match in the accumulators
            east_won = winner_id == east_id
            kim_cat = KIMARITE_TO_CATEGORY.get(kimarite, "other")

            # Store bout records for sequence building
            prof_ea = self.profiles.get(east_id, {})
            prof_we = self.profiles.get(west_id, {})
            east_rank = self._get_rank_value(east_id, basho_id)
            west_rank = self._get_rank_value(west_id, basho_id)
            e_acc, w_acc = accums[east_id], accums[west_id]

            # Career WR *before* this bout (already computed in accum)
            e_career_wr = e_acc.total_wins / e_acc.total_matches if e_acc.total_matches else 0.5
            w_career_wr = w_acc.total_wins / w_acc.total_matches if w_acc.total_matches else 0.5

            # Basho WR before this bout
            e_basho_rec = e_acc.basho_records.get(basho_id)
            e_basho_wr = e_basho_rec[0] / e_basho_rec[1] if e_basho_rec and e_basho_rec[1] > 0 else 0.5
            w_basho_rec = w_acc.basho_records.get(basho_id)
            w_basho_wr = w_basho_rec[0] / w_basho_rec[1] if w_basho_rec and w_basho_rec[1] > 0 else 0.5

            e_age = self._get_age(east_id, match_date)
            w_age = self._get_age(west_id, match_date)

            e_acc.bout_history.append(_BoutRecord(
                won=east_won, own_rank=east_rank, opp_rank=west_rank,
                weight_diff=float(prof_ea.get("weight", 140)) - float(prof_we.get("weight", 140)),
                height_diff=float(prof_ea.get("height", 180)) - float(prof_we.get("height", 180)),
                age_diff=e_age - w_age, day=day, basho_id=basho_id,
                kimarite_cat=kim_cat, basho_wr_before=e_basho_wr,
                career_wr_before=e_career_wr, match_date=match_date,
            ))
            w_acc.bout_history.append(_BoutRecord(
                won=not east_won, own_rank=west_rank, opp_rank=east_rank,
                weight_diff=float(prof_we.get("weight", 140)) - float(prof_ea.get("weight", 140)),
                height_diff=float(prof_we.get("height", 180)) - float(prof_ea.get("height", 180)),
                age_diff=w_age - e_age, day=day, basho_id=basho_id,
                kimarite_cat=kim_cat, basho_wr_before=w_basho_wr,
                career_wr_before=w_career_wr, match_date=match_date,
            ))

            accums[east_id].record_match(east_won, basho_id, day, division, kimarite, match_date)
            accums[west_id].record_match(not east_won, basho_id, day, division, kimarite, match_date)

            # ELO update (K=32)
            K = 32.0
            e_elo = e_acc.elo
            w_elo = w_acc.elo
            expected_e = 1.0 / (1.0 + 10.0 ** ((w_elo - e_elo) / 400.0))
            score_e = 1.0 if east_won else 0.0
            e_acc.elo += K * (score_e - expected_e)
            w_acc.elo += K * ((1.0 - score_e) - (1.0 - expected_e))

            h2h.total += 1
            if (east_id == h2h_key[0] and east_won) or (east_id != h2h_key[0] and not east_won):
                h2h.wins_a += 1

        self._accums = accums  # Store for sequence building
        return pd.DataFrame(rows)

    def build_rich_sequences(self, df: pd.DataFrame, seq_len: int = 15) -> tuple:
        """Build rich per-step sequence arrays from stored bout histories.

        Must be called after build_bout_features().

        Returns:
            seqs_a: (N, seq_len, SEQ_STEP_DIM) east rikishi sequences
            seqs_b: (N, seq_len, SEQ_STEP_DIM) west rikishi sequences
            matchup_vals: (N, matchup_dim)
            labels: (N,)
        """
        accums = self._accums
        style_cats = ["push", "throw", "belt", "leg", "other"]
        matchup_cols = [c for c in BOUT_FEATURE_NAMES if not c.startswith("diff_")]
        matchup_vals = df[matchup_cols].values.astype(np.float32)
        labels = df["label"].values.astype(np.float32)

        n = len(df)
        seqs_a = np.zeros((n, seq_len, SEQ_STEP_DIM), dtype=np.float32)
        seqs_b = np.zeros((n, seq_len, SEQ_STEP_DIM), dtype=np.float32)

        # Build index: for each rikishi, which df rows are theirs (in order)?
        # bout_history is already in chronological order, one entry per match.
        # df row i corresponds to match i. For each rikishi in row i, we need
        # to find how many bouts they'd had before this one.
        rikishi_bout_count: dict[int, int] = defaultdict(int)

        print(f"Building rich sequences (seq_len={seq_len}, step_dim={SEQ_STEP_DIM})...")
        for i in range(n):
            if i % 5000 == 0:
                print(f"  {i}/{n}")
            east_id = int(df.iloc[i]["eastId"])
            west_id = int(df.iloc[i]["westId"])

            for rid, seq_arr in [(east_id, seqs_a), (west_id, seqs_b)]:
                bout_idx = rikishi_bout_count[rid]
                history = accums[rid].bout_history
                start = max(0, bout_idx - seq_len)
                recent = history[start:bout_idx]
                offset = seq_len - len(recent)

                prev_date = None
                for j, br in enumerate(recent):
                    step = np.zeros(SEQ_STEP_DIM, dtype=np.float32)
                    step[0] = 1.0 if br.won else 0.0
                    step[1] = br.own_rank / 50.0  # normalize rank
                    step[2] = br.opp_rank / 50.0
                    step[3] = (br.own_rank - br.opp_rank) / 50.0
                    step[4] = br.weight_diff / 50.0  # normalize weight diff
                    step[5] = br.height_diff / 20.0  # normalize height diff
                    step[6] = br.age_diff / 10.0  # normalize age diff
                    step[7] = br.day / 15.0  # day in basho normalized
                    # days since prev bout
                    if prev_date is not None:
                        step[8] = min((br.match_date - prev_date).days, 180) / 180.0
                    else:
                        step[8] = 1.0  # first bout = max gap
                    step[9] = br.basho_wr_before
                    step[10] = br.career_wr_before
                    # kimarite one-hot
                    for k, cat in enumerate(style_cats):
                        if br.kimarite_cat == cat:
                            step[11 + k] = 1.0
                    seq_arr[i, offset + j, :] = step
                    prev_date = br.match_date

                rikishi_bout_count[rid] = bout_idx + 1

        seqs_a = np.nan_to_num(seqs_a)
        seqs_b = np.nan_to_num(seqs_b)
        matchup_vals = np.nan_to_num(matchup_vals)

        return seqs_a, seqs_b, matchup_vals, labels

    # --- Methods for single-bout inference (used by predict.py) ---

    def build_rikishi_features(
        self,
        rikishi_id: int,
        match_date: datetime,
        basho_id: str,
        day: int,
        prior_matches: list[dict],
        basho_list: list[str],
    ) -> np.ndarray:
        """Build feature vector for one rikishi from a list of prior matches.
        Used for single-bout inference (not bulk training).
        """
        accum = _RikishiAccum()
        # Track ELO for all rikishi seen, to compute accurate ELO
        elos: dict[int, float] = defaultdict(lambda: 1500.0)

        for m in prior_matches:
            eid = m.get("eastId")
            wid = m.get("westId")
            if not eid or not wid:
                continue
            winner = m.get("winnerId")
            east_won = winner == eid
            m_date = _parse_basho_date(m.get("bashoId", "")) + timedelta(days=m.get("day", 1) - 1)

            # Update ELO for all participants
            K = 32.0
            expected_e = 1.0 / (1.0 + 10.0 ** ((elos[wid] - elos[eid]) / 400.0))
            score_e = 1.0 if east_won else 0.0
            elos[eid] += K * (score_e - expected_e)
            elos[wid] += K * ((1.0 - score_e) - (1.0 - expected_e))

            if eid != rikishi_id and wid != rikishi_id:
                continue
            won = winner == rikishi_id
            accum.record_match(
                won,
                m.get("bashoId", ""),
                m.get("day", 1),
                m.get("division", ""),
                m.get("kimarite", ""),
                m_date,
            )

        accum.elo = elos[rikishi_id]
        basho_idx = {b: i for i, b in enumerate(basho_list)}
        return self._features_from_accum(rikishi_id, accum, match_date, basho_id, day, basho_list, basho_idx)

    def build_matchup_features(
        self,
        rikishi_a: int,
        rikishi_b: int,
        feats_a: np.ndarray,
        feats_b: np.ndarray,
        prior_matches: list[dict],
    ) -> np.ndarray:
        """Build matchup features for a bout between A and B."""
        h2h_total = 0
        h2h_wins = 0
        for m in prior_matches:
            if {m.get("eastId"), m.get("westId")} == {rikishi_a, rikishi_b}:
                h2h_total += 1
                if m.get("winnerId") == rikishi_a:
                    h2h_wins += 1
        h2h_wr = h2h_wins / h2h_total if h2h_total else 0.5

        prof_a = self.profiles.get(rikishi_a, {})
        prof_b = self.profiles.get(rikishi_b, {})
        rank_diff = float(feats_a[3] - feats_b[3])
        weight_diff = float(prof_a.get("weight", 140)) - float(prof_b.get("weight", 140))
        height_diff = float(prof_a.get("height", 180)) - float(prof_b.get("height", 180))
        age_diff = float(feats_a[2] - feats_b[2])

        n_rf = len(RIKISHI_FEATURES)
        push_idx = n_rf - len(STYLE_CATEGORIES)
        belt_idx = push_idx + 2
        style_push_diff = float(feats_a[push_idx] - feats_b[push_idx])
        style_belt_diff = float(feats_a[belt_idx] - feats_b[belt_idx])

        elo_diff = float(feats_a[8] - feats_b[8])  # elo index

        return np.array([
            h2h_wr, float(h2h_total), rank_diff, weight_diff,
            height_diff, age_diff, style_push_diff, style_belt_diff,
            elo_diff, 1.0,  # east_side: caller convention is A=east
        ], dtype=np.float32)

    def build_sequence_features(
        self, rikishi_id: int, match_date: datetime, basho_id: str,
        day: int, prior_matches: list[dict], basho_list: list[str],
        seq_len: int = 30,
    ) -> np.ndarray:
        """Build a sequence of per-bout feature vectors for the LSTM."""
        own_matches = [
            m for m in prior_matches
            if m.get("eastId") == rikishi_id or m.get("westId") == rikishi_id
        ]
        recent = own_matches[-seq_len:]

        feat_dim = len(RIKISHI_FEATURES)
        seq = np.zeros((seq_len, feat_dim), dtype=np.float32)

        for j, m in enumerate(recent):
            idx_in_prior = prior_matches.index(m) if m in prior_matches else 0
            m_date = _parse_basho_date(m.get("bashoId", basho_id)) + timedelta(days=m.get("day", 1) - 1)
            m_basho = m.get("bashoId", basho_id)
            m_day = m.get("day", 1)
            feats = self.build_rikishi_features(
                rikishi_id, m_date, m_basho, m_day,
                prior_matches[:idx_in_prior], basho_list,
            )
            offset = seq_len - len(recent)
            seq[offset + j, :] = feats

        return seq
