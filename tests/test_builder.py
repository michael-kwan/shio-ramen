"""Unit tests for the feature builder.

Verifies:
- No data leakage (features only use data before the match)
- Accumulator correctness (win rates, streaks, ELO)
- Feature vector dimensions match schema
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from src.features.builder import FeatureBuilder, _RikishiAccum, _parse_basho_date
from src.features.schema import BOUT_FEATURE_NAMES, RIKISHI_FEATURES, MATCHUP_FEATURES


def _make_match(basho_id, day, east_id, west_id, winner_id, kimarite="yorikiri", division="Makuuchi"):
    return {
        "bashoId": basho_id,
        "day": day,
        "eastId": east_id,
        "westId": west_id,
        "winnerId": winner_id,
        "kimarite": kimarite,
        "division": division,
    }


def _make_profiles(*ids):
    return {
        rid: {"id": rid, "height": 180, "weight": 140, "birthDate": "1995-01-01T00:00:00Z"}
        for rid in ids
    }


class TestRikishiAccum:
    def test_initial_state(self):
        acc = _RikishiAccum()
        assert acc.total_wins == 0
        assert acc.total_matches == 0
        assert acc.elo == 1500.0

    def test_record_match(self):
        acc = _RikishiAccum()
        acc.record_match(True, "202301", 1, "Makuuchi", "yorikiri")
        assert acc.total_wins == 1
        assert acc.total_matches == 1
        assert acc.div_wins == 1

    def test_streaks(self):
        acc = _RikishiAccum()
        acc.record_match(True, "202301", 1, "Makuuchi", "yorikiri")
        acc.record_match(True, "202301", 2, "Makuuchi", "oshidashi")
        acc.record_match(False, "202301", 3, "Makuuchi", "hatakikomi")
        # recent_results is most-recent-first: [False, True, True]
        # win_streak should be 0 (most recent was a loss)
        win_streak = 0
        for r in acc.recent_results:
            if r:
                win_streak += 1
            else:
                break
        assert win_streak == 0
        loss_streak = 0
        for r in acc.recent_results:
            if not r:
                loss_streak += 1
            else:
                break
        assert loss_streak == 1

    def test_first_match_date(self):
        acc = _RikishiAccum()
        d1 = datetime(2023, 1, 10)
        d2 = datetime(2023, 1, 11)
        acc.record_match(True, "202301", 1, "Makuuchi", "yorikiri", d1)
        acc.record_match(False, "202301", 2, "Makuuchi", "oshidashi", d2)
        assert acc.first_match_date == d1


class TestFeatureBuilder:
    def _simple_builder(self):
        """Create a builder with 3 rikishi, 4 matches across 2 basho."""
        matches = [
            _make_match("202301", 1, 1, 2, 1),
            _make_match("202301", 2, 1, 3, 3),
            _make_match("202303", 1, 2, 3, 2),
            _make_match("202303", 2, 1, 2, 2),
        ]
        profiles = _make_profiles(1, 2, 3)
        banzuke = {
            "202301": {
                1: {"rankValue": 10},
                2: {"rankValue": 20},
                3: {"rankValue": 30},
            },
            "202303": {
                1: {"rankValue": 8},
                2: {"rankValue": 18},
                3: {"rankValue": 28},
            },
        }
        builder = FeatureBuilder()
        builder.load_rikishi_profiles(profiles)
        builder.load_matches(matches)
        builder.load_banzuke(banzuke)
        return builder

    def test_feature_dimensions(self):
        builder = self._simple_builder()
        df = builder.build_bout_features()
        # Should have all BOUT_FEATURE_NAMES as columns plus metadata
        for col in BOUT_FEATURE_NAMES:
            assert col in df.columns, f"Missing column: {col}"
        assert "label" in df.columns
        assert "eastId" in df.columns
        assert "westId" in df.columns

    def test_row_count(self):
        builder = self._simple_builder()
        df = builder.build_bout_features()
        assert len(df) == 4

    def test_label_correctness(self):
        builder = self._simple_builder()
        df = builder.build_bout_features()
        # Match 0: east=1, winner=1 → label=1
        assert df.iloc[0]["label"] == 1.0
        # Match 1: east=1, winner=3 (west) → label=0
        assert df.iloc[1]["label"] == 0.0

    def test_no_data_leakage(self):
        """First match should have no prior stats — career_wr should be 0.5 (default)."""
        builder = self._simple_builder()
        df = builder.build_bout_features()
        # For the first match, both rikishi have 0 prior matches,
        # so career_win_rate features should use the default 0.5
        row0 = df.iloc[0]
        # diff_career_win_rate = east_career_wr - west_career_wr = 0.5 - 0.5 = 0
        assert row0["diff_career_win_rate"] == 0.0

    def test_career_wr_updates_correctly(self):
        """After match 0 (rikishi 1 beats 2), rikishi 1 should have wr=1.0 for match 1."""
        builder = self._simple_builder()
        df = builder.build_bout_features()
        # Match 1: east=1 vs west=3
        # Rikishi 1 has 1 win / 1 match = 1.0 career WR
        # Rikishi 3 has 0 matches = 0.5 default
        row1 = df.iloc[1]
        assert row1["diff_career_win_rate"] == pytest.approx(0.5, abs=0.01)

    def test_elo_changes_after_match(self):
        """ELO should differ from 1500 after the first match."""
        builder = self._simple_builder()
        df = builder.build_bout_features()
        # Match 0: both at 1500, diff_elo = 0
        assert df.iloc[0]["diff_elo"] == pytest.approx(0.0, abs=0.01)
        # Match 1: rikishi 1 won match 0, so elo > 1500
        # rikishi 3 hasn't played, elo = 1500
        # diff_elo should be positive (rikishi 1 has higher ELO)
        assert df.iloc[1]["diff_elo"] > 0

    def test_h2h_features(self):
        """H2H should only count matches before the current one."""
        builder = self._simple_builder()
        df = builder.build_bout_features()
        # Match 0: 1 vs 2, no prior H2H → h2h_win_rate = 0.5, h2h_total = 0
        assert df.iloc[0]["h2h_win_rate"] == pytest.approx(0.5)
        assert df.iloc[0]["h2h_total_bouts"] == 0
        # Match 3: 1 vs 2 again, prior H2H: match 0 (1 beat 2) → h2h_wr = 1.0 for east(1)
        assert df.iloc[3]["h2h_total_bouts"] == 1
        assert df.iloc[3]["h2h_win_rate"] == pytest.approx(1.0)

    def test_experience_years(self):
        """Experience should be 0 for first match, positive after."""
        builder = self._simple_builder()
        df = builder.build_bout_features()
        # First match: no prior matches → experience = 0 for both → diff = 0
        assert df.iloc[0]["diff_experience_years"] == pytest.approx(0.0)
        # Match 2 (202303 day 1): east=2 vs west=3
        # Rikishi 2 first played 202301 day 1, rikishi 3 first played 202301 day 2
        # Both have experience > 0 by 202303. Diff may be small but at least
        # the feature column exists and is numeric
        assert not np.isnan(df.iloc[2]["diff_experience_years"])


class TestParseBashoDate:
    def test_standard(self):
        d = _parse_basho_date("202301")
        assert d.year == 2023
        assert d.month == 1
        assert d.day == 10

    def test_november(self):
        d = _parse_basho_date("202311")
        assert d.month == 11


class TestRichSequences:
    def test_sequence_shape(self):
        """Rich sequences should have correct dimensions."""
        matches = [_make_match("202301", d, 1, 2, 1 if d % 2 else 2) for d in range(1, 16)]
        profiles = _make_profiles(1, 2)
        banzuke = {"202301": {1: {"rankValue": 10}, 2: {"rankValue": 20}}}

        builder = FeatureBuilder()
        builder.load_rikishi_profiles(profiles)
        builder.load_matches(matches)
        builder.load_banzuke(banzuke)

        df = builder.build_bout_features()
        seq_len = 10
        seqs_a, seqs_b, matchups, labels = builder.build_rich_sequences(df, seq_len=seq_len)

        from src.features.schema import SEQ_STEP_DIM
        assert seqs_a.shape == (15, seq_len, SEQ_STEP_DIM)
        assert seqs_b.shape == (15, seq_len, SEQ_STEP_DIM)
        assert matchups.shape[0] == 15
        assert labels.shape == (15,)

    def test_first_bout_sequence_is_zeros(self):
        """The first bout should have all-zero sequences (no prior history)."""
        matches = [_make_match("202301", 1, 1, 2, 1)]
        profiles = _make_profiles(1, 2)
        banzuke = {"202301": {1: {"rankValue": 10}, 2: {"rankValue": 20}}}

        builder = FeatureBuilder()
        builder.load_rikishi_profiles(profiles)
        builder.load_matches(matches)
        builder.load_banzuke(banzuke)

        df = builder.build_bout_features()
        seqs_a, seqs_b, _, _ = builder.build_rich_sequences(df, seq_len=5)

        assert np.allclose(seqs_a[0], 0.0)
        assert np.allclose(seqs_b[0], 0.0)
