import os
import warnings
import joblib
import numpy as np
import pandas as pd


class LiveAuctionAgent:
    def __init__(self):
        # Initial bankroll
        self.bankroll = 500000.0

        # Current car state
        self.predicted_value = 0.0
        self.round_number = 0
        self.unseen_risk = 0
        self.rare_risk = 0

        # Relative path loading: works regardless of Arena working directory
        base_path = os.path.dirname(os.path.abspath(__file__))

        model_path = os.path.join(base_path, "model_KriishivFernandes.pkl")
        encoders_path = os.path.join(base_path, "encoders_KriishivFernandes.pkl")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = joblib.load(model_path)
            self.encoders = joblib.load(encoders_path)

        self.numeric_features = self.encoders["numeric_features"]
        self.categorical_features = self.encoders["categorical_features"]

    # -----------------------------
    # Helper functions
    # -----------------------------

    def _clean_text(self, value):
        if value is None:
            return "unknown"
        try:
            if pd.isna(value):
                return "unknown"
        except Exception:
            pass
        return str(value).lower().strip()

    def _group_body(self, x):
        x = self._clean_text(x)

        if "cab" in x or x in ["supercrew", "crewmax cab", "double cab", "quad cab", "king cab"]:
            return "cab"
        elif "coupe" in x or x == "koup":
            return "coupe"
        elif "convertible" in x:
            return "convertible"
        elif "wagon" in x:
            return "wagon"
        elif "van" in x or "minivan" in x:
            return "van"
        elif "suv" in x:
            return "suv"
        elif "sedan" in x:
            return "sedan"
        elif "hatchback" in x:
            return "hatchback"
        else:
            return "other"

    def _safe_float(self, value, default=np.nan):
        try:
            if value is None or pd.isna(value):
                return default
            return float(value)
        except Exception:
            return default

    def _safe_int(self, value, default=0):
        try:
            if value is None or pd.isna(value):
                return default
            return int(value)
        except Exception:
            return default

    # -----------------------------
    # Main analysis function
    # -----------------------------

    def analyze_item(self, item_features: dict):
        # Reset per-car state
        self.predicted_value = 0.0
        self.round_number = 0
        self.unseen_risk = 0
        self.rare_risk = 0

        # -----------------------------
        # 1. Raw numeric values
        # -----------------------------
        year = self._safe_int(item_features.get("year", 0), default=0)
        condition = self._safe_float(item_features.get("condition", np.nan))
        odometer = self._safe_float(item_features.get("odometer", np.nan))

        # Suspicious odometer placeholders
        if odometer in [1, 999999]:
            odometer = np.nan

        condition_missing = int(pd.isna(condition))
        odometer_missing = int(pd.isna(odometer))

        if pd.isna(condition):
            condition = float(self.encoders["condition_median"])

        if pd.isna(odometer):
            odometer = float(self.encoders["odometer_median"])

        # -----------------------------
        # 2. Raw categorical cleaning
        # -----------------------------
        make = self._clean_text(item_features.get("make", "unknown"))
        model = self._clean_text(item_features.get("model", "unknown"))
        trim = self._clean_text(item_features.get("trim", "unknown"))
        body = self._clean_text(item_features.get("body", "unknown"))
        transmission = self._clean_text(item_features.get("transmission", "unknown"))
        state = self._clean_text(item_features.get("state", "unknown"))
        color = self._clean_text(item_features.get("color", "unknown"))
        interior = self._clean_text(item_features.get("interior", "unknown"))

        # Clean make variants
        make_mapping = self.encoders["make_mapping"]
        make = make_mapping.get(make, make)

        # -----------------------------
        # 3. Basic engineered numeric features
        # -----------------------------
        age = 2026 - year
        if age < 1:
            age = 1

        miles_peryear = odometer / max(age, 1)
        log_odometer = np.log1p(odometer)
        log_miles_peryear = np.log1p(miles_peryear)

        bad_condition = int(condition < 2)
        good_condition = int(condition >= 4)

        effective_wear = np.log1p(odometer) * (6 - condition)

        if condition == 0:
            wear_ratio = 0.0
        else:
            wear_ratio = np.log1p(odometer) / condition

        # -----------------------------
        # 4. Grouped categorical features
        # -----------------------------

        # Body
        body_group = self._group_body(body)

        # Body-transmission interaction
        body_transmission = body_group + "_" + transmission

        # State group
        common_states = set(self.encoders["common_states"])
        if state in common_states:
            state_group = state
        else:
            state_group = "other"
            self.rare_risk += 1

        # Color group
        common_colors = set(self.encoders["common_colors"])
        if color in common_colors:
            color_group = color
        else:
            color_group = "other"
            self.rare_risk += 1

        # Interior group
        common_interiors = set(self.encoders["common_interiors"])
        if interior in common_interiors:
            interior_group = interior
        else:
            interior_group = "other"
            self.rare_risk += 1

        # Make group
        rare_makes = set(self.encoders["rare_makes"])
        luxury_rare_makes = set(self.encoders["luxury_rare_makes"])

        if make in rare_makes:
            if make in luxury_rare_makes:
                make_group = "luxury_other"
            else:
                make_group = "normal_other"
            self.rare_risk += 1
        else:
            make_group = make

        # Model group
        common_models = set(self.encoders["common_models"])
        if model in common_models:
            model_group = model
        else:
            model_group = "other"
            self.unseen_risk += 1

        # Trim group
        common_trims = set(self.encoders["common_trims"])
        if trim in common_trims:
            trim_group = trim
        else:
            trim_group = "other"
            self.rare_risk += 1

        # Make-model interaction
        make_model = make_group + "_" + model_group

        common_make_models = set(self.encoders["common_make_models"])
        if make_model in common_make_models:
            make_model_group = make_model
        else:
            make_model_group = "other"
            self.unseen_risk += 1

        # Make-model-trim interaction
        make_model_trim = make_group + "_" + model_group + "_" + trim_group

        common_mmt = set(self.encoders.get("common_make_model_trim", []))
        if make_model_trim in common_mmt:
            make_model_trim_group = make_model_trim
        else:
            make_model_trim_group = "other"
            self.unseen_risk += 1

        # Optional make_body_group support, only if your final model used it
        make_body = make_group + "_" + body_group
        common_make_body = set(self.encoders.get("common_make_body", []))
        if make_body in common_make_body:
            make_body_group = make_body
        else:
            make_body_group = "other"

        # -----------------------------
        # 5. Frequency encoding using saved train maps
        # -----------------------------
        freq_maps = self.encoders["freq_maps"]

        model_group_freq = freq_maps.get("model_group", {}).get(model_group, 0)
        trim_group_freq = freq_maps.get("trim_group", {}).get(trim_group, 0)
        make_model_group_freq = freq_maps.get("make_model_group", {}).get(make_model_group, 0)

        # -----------------------------
        # 6. Luxury features
        # -----------------------------
        luxury_makes = set(self.encoders.get("luxury_makes", []))

        luxury_make = int(make_group in luxury_makes or make in luxury_makes)
        luxury_age = luxury_make * age
        luxury_log_odometer = luxury_make * log_odometer

        # -----------------------------
        # 7. Build one-row dataframe
        # -----------------------------
        row = {
            # Original useful numeric
            "year": year,
            "condition": condition,
            "odometer": odometer,

            # Missing flags
            "condition_missing": condition_missing,
            "odometer_missing": odometer_missing,

            # Engineered numeric
            "age": age,
            "miles_peryear": miles_peryear,
            "log_odometer": log_odometer,
            "log_miles_peryear": log_miles_peryear,
            "bad_condition": bad_condition,
            "good_condition": good_condition,
            "effective_wear": effective_wear,
            "wear_ratio": wear_ratio,

            # Frequency features
            "model_group_freq": model_group_freq,
            "trim_group_freq": trim_group_freq,
            "make_model_group_freq": make_model_group_freq,

            # Luxury features
            "luxury_make": luxury_make,
            "luxury_age": luxury_age,
            "luxury_log_odometer": luxury_log_odometer,

            # Categorical features
            "make_group": make_group,
            "model_group": model_group,
            "trim_group": trim_group,
            "make_model_group": make_model_group,
            "make_model_trim_group": make_model_trim_group,
            "body_group": body_group,
            "body_transmission": body_transmission,
            "state_group": state_group,
            "color_group": color_group,
            "interior_group": interior_group,
            "transmission": transmission,
            "make_body_group": make_body_group
        }

        # Keep exactly the columns used during training
        final_cols = self.numeric_features + self.categorical_features

        final_row = {}
        for col in final_cols:
            if col in row:
                final_row[col] = row[col]
            else:
                # Safe fallback if a feature exists in training but was not created here
                if col in self.numeric_features:
                    final_row[col] = 0.0
                else:
                    final_row[col] = "unknown"

        input_df = pd.DataFrame([final_row], columns=final_cols)

        # Ensure categorical columns are strings
        for col in self.categorical_features:
            if col in input_df.columns:
                input_df[col] = input_df[col].astype(str)

        # -----------------------------
        # 8. Predict price
        # -----------------------------
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred_log = self.model.predict(input_df)

        # Model was trained on log1p(sellingprice)
        predicted_price = float(np.expm1(pred_log[0]))

        if predicted_price < 0:
            predicted_price = 0.0

        self.predicted_value = predicted_price

    # -----------------------------
    # Bidding policy
    # -----------------------------

    def place_bid(self, current_highest_bid: float) -> float:
        self.round_number += 1

        if self.predicted_value <= 0:
            return 0.0

        # Avoid very expensive/outlier cars
        if self.predicted_value > 150000:
            return 0.0

        # Avoid very unfamiliar cars
        if self.unseen_risk >= 3:
            return 0.0

        # Slightly more aggressive final max willingness
        base_profit_margin = 0.95

        # Softer risk penalties
        risk_factor = max(0.86, 1.0 - 0.03 * self.unseen_risk)
        rare_factor = max(0.90, 1.0 - 0.02 * self.rare_risk)

        # Bankroll control
        if self.bankroll < 100000:
            bankroll_factor = 0.88
        elif self.bankroll < 250000:
            bankroll_factor = 0.94
        else:
            bankroll_factor = 1.00

        final_max_bid = (
            self.predicted_value
            * base_profit_margin
            * risk_factor
            * rare_factor
            * bankroll_factor
        )

        # Avoid spending too much bankroll on one car
        if final_max_bid > 0.25 * self.bankroll:
            return 0.0

        # More aggressive round-wise pacing
        round_pacing = [0.70, 0.80, 0.88, 0.94, 0.99, 1.00]
        idx = min(self.round_number - 1, len(round_pacing) - 1)

        round_max_bid = final_max_bid * round_pacing[idx]

        min_next_bid = current_highest_bid + 50.0

        # Fold if the next required bid is already too high
        if min_next_bid > round_max_bid:
            return 0.0

        # Larger jumps in later rounds
        gap_aggression = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
        aggression = gap_aggression[idx]

        proposed_bid = current_highest_bid + aggression * (
            round_max_bid - current_highest_bid
        )

        my_next_bid = max(min_next_bid, proposed_bid)

        # Round upward to nearest 50
        my_next_bid = np.ceil(my_next_bid / 50.0) * 50.0

        if my_next_bid <= round_max_bid and my_next_bid <= self.bankroll:
            return float(my_next_bid)

        return 0.0

    def auction_result(self, won, winning_bid, actual_price, current_bankroll):
        # Arena gives official updated bankroll
        self.bankroll = float(current_bankroll)