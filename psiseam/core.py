import math
from collections import deque
from typing import Any, Dict, List, Optional

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore


class PsiSeamNormalizer:
    """Self-calibrating rolling EMA normalizer mapping raw streams into conserved 0.9999 weights."""

    def __init__(self, alpha: float = 0.25):
        self.alpha = alpha
        self.ema_e: Optional[float] = None
        self.ema_b: Optional[float] = None
        self.ema_c: Optional[float] = None

    def _update(self, current: Optional[float], val: float) -> float:
        clamped = max(1e-6, float(val))
        if current is None:
            return clamped
        return self.alpha * clamped + (1.0 - self.alpha) * current

    def normalize_triad(self, raw_e: float, raw_b: float, raw_c: float) -> Dict[str, float]:
        self.ema_e = self._update(self.ema_e, raw_e)
        self.ema_b = self._update(self.ema_b, raw_b)
        self.ema_c = self._update(self.ema_c, raw_c)

        rel_e = max(1e-6, float(raw_e)) / self.ema_e
        rel_b = max(1e-6, float(raw_b)) / self.ema_b
        rel_c = max(1e-6, float(raw_c)) / self.ema_c

        total = rel_e + rel_b + rel_c
        macro_pool = 0.9999
        return {
            "E": (rel_e / total) * macro_pool,
            "B": (rel_b / total) * macro_pool,
            "C": (rel_c / total) * macro_pool,
        }


class PsiSeamKernel:
    """
    3+1 Holographic PsiSeam Kernel implementing Psi = M * R^2 with Fractal Sub-Triads (depth=0..1).
    Enforces exact 64-bit conservation: E + B + C + O (0.0001) = 1.0000.
    """

    PROFILES = {
        "TIGHT": {"floor": 0.3000, "ceiling": 0.3600, "sprint_window": 0, "cooldown_window": 2},
        "STANDARD": {"floor": 0.2000, "ceiling": 0.4000, "sprint_window": 1, "cooldown_window": 2},
        "WIDE": {"floor": 0.1000, "ceiling": 0.5500, "sprint_window": 3, "cooldown_window": 1},
    }

    def __init__(
        self,
        profile: str = "STANDARD",
        depth: int = 0,
        pillar_role: str = "ROOT",
        parent: Optional["PsiSeamKernel"] = None,
        enable_sub_triads: bool = True,
        memory_capacity: int = 256,
    ):
        if profile not in self.PROFILES:
            raise ValueError(f"Invalid profile '{profile}'. Choose from {list(self.PROFILES.keys())}.")

        self.profile_name = profile
        self.bounds = self.PROFILES[profile]
        self.depth = depth
        self.pillar_role = pillar_role
        self.parent = parent
        self.hard_stop_floor = 0.0500

        self.immutable_seed = {"E": 0.3333, "B": 0.3333, "C": 0.3333, "O": 0.0001}
        self.weights = self.immutable_seed.copy()

        self.sprint_timer = 0
        self.cooldown_timer = 0
        self.base_damping_factor = 0.35
        self.damping_factor = self.base_damping_factor
        self.telemetry_memory: deque = deque(maxlen=memory_capacity)
        self.escalation_log: List[Dict[str, Any]] = []

        self.sub_kernels: Dict[str, "PsiSeamKernel"] = {}
        if depth == 0 and enable_sub_triads:
            for role in ["E", "B", "C"]:
                self.sub_kernels[role] = PsiSeamKernel(
                    profile=profile,
                    depth=1,
                    pillar_role=role,
                    parent=self,
                    enable_sub_triads=False,
                )

    def verify_core_integrity(self) -> bool:
        """Layer 5: Verifies +/- 1% tolerance on the 0.0001 Seam."""
        drift = abs(self.weights["O"] - self.immutable_seed["O"])
        if drift > (self.immutable_seed["O"] * 0.01):
            self.weights = self.immutable_seed.copy()
            self.sprint_timer = 0
            self.cooldown_timer = 0
            self.damping_factor = self.base_damping_factor
            return False
        return True

    def _normalize_macro_pool(self) -> None:
        pillars = ["E", "B", "C"]
        for p in pillars:
            self.weights[p] = max(self.hard_stop_floor, self.weights[p])
        pool_sum = sum(self.weights[p] for p in pillars)
        target_pool = 1.0 - self.weights["O"]
        scale = target_pool / pool_sum
        for p in pillars:
            self.weights[p] *= scale

    def _rebalance_to_parity(self, rate: float) -> None:
        for p in ["E", "B", "C"]:
            diff = 0.3333 - self.weights[p]
            self.weights[p] += diff * rate
        self._normalize_macro_pool()

    def receive_child_escalation(
        self, child_pillar: str, severity: float, child_report: Dict[str, Any]
    ) -> None:
        """Upward fractal coupling: micro-Seam shock nudges macro-timeline posture."""
        self.escalation_log.append(
            {
                "from_pillar": child_pillar,
                "child_depth": child_report.get("depth"),
                "severity": round(severity, 6),
                "child_mode": child_report.get("regime"),
            }
        )
        child = self.sub_kernels.get(child_pillar)
        if child is not None:
            localized_rate = min(0.85, max(0.45, severity))
            child._rebalance_to_parity(rate=localized_rate)
            child.cooldown_timer = max(child.cooldown_timer, 1)

        nudge = min(0.025, severity * 0.04)
        self.weights["C"] += nudge
        self.weights["E"] = max(self.hard_stop_floor, self.weights["E"] - nudge)
        self._normalize_macro_pool()

    def step(
        self,
        raw_weights: Dict[str, float],
        variance: float = 0.05,
        external_shift: bool = False,
        seam_perturbation: float = 0.0,
        micro_packets: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """Executes one non-linear Seam slicing cycle evaluating Psi = M * R^2."""
        if self.sprint_timer > 0:
            self.sprint_timer -= 1
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1

        if seam_perturbation != 0.0:
            self.weights["O"] += seam_perturbation

        # Layer 5: Seam Integrity Check
        if not self.verify_core_integrity():
            report = self._build_report("HOLOGRAPHIC_QUARANTINE_RESET", "LAYER_5_SEAM_PERIMETER", 0.0)
            self.telemetry_memory.append(report)
            return report

        # Step 1: Execute depth=1 Fractal Sub-Triads if micro-packets are supplied
        child_reports: Dict[str, Any] = {}
        if self.sub_kernels and micro_packets:
            for role, packets in micro_packets.items():
                if role in self.sub_kernels:
                    for pkt in packets:
                        c_rep = self.sub_kernels[role].step(
                            raw_weights=pkt["raw_weights"],
                            variance=pkt.get("variance", 0.05),
                            external_shift=pkt.get("external_shift", False),
                        )
                        child_reports[role] = c_rep

        # Step 2: Blend incoming normalized weights into conserved macro-pool
        blend = 0.45
        for p in ["E", "B", "C"]:
            self.weights[p] = (1.0 - blend) * self.weights[p] + blend * raw_weights[p]
        self._normalize_macro_pool()

        hard_floor = self.bounds["floor"]
        hard_ceiling = self.bounds["ceiling"]
        soft_floor = hard_floor + 0.02
        soft_ceiling = hard_ceiling - 0.02

        # Step 3: Layer 4 Hard Breach (Novelty Shock / Coherence Collapse)
        if self.weights["C"] > hard_ceiling or self.weights["B"] < hard_floor:
            overrun = max(self.weights["C"] - hard_ceiling, hard_floor - self.weights["B"], 0.05)
            self._rebalance_to_parity(rate=0.65)
            self.cooldown_timer = self.bounds["cooldown_window"]
            report = self._build_report(
                "MODE_A_HARD_STABILIZE", "LAYER_4_HARD_BOUNDARY", 0.65, child_reports
            )
            if self.parent is not None:
                self.parent.receive_child_escalation(self.pillar_role, overrun * 4.0, report)
            self.telemetry_memory.append(report)
            return report

        # Step 4: Layer 3 Asymmetric Soft Window (Entropy Damping)
        if self.weights["C"] > soft_ceiling or self.weights["B"] < soft_floor:
            applied_damping = self.damping_factor
            self._rebalance_to_parity(rate=applied_damping)
            report = self._build_report(
                "MODE_A_PROPORTIONAL_DAMPING",
                "LAYER_3_SOFT_WARNING",
                applied_damping,
                child_reports,
            )
            if self.parent is not None:
                self.parent.receive_child_escalation(self.pillar_role, 0.35, report)
            self.telemetry_memory.append(report)
            return report

        # Momentum Glide: High Efficiency (E) without Chaos (C) compresses Psi smoothly
        if self.weights["E"] > soft_ceiling and self.weights["C"] < 0.32:
            report = self._build_report(
                "MOMENTUM_GLIDE", "LAYER_1_FLOW_COMPRESSION", 0.0, child_reports
            )
            self.telemetry_memory.append(report)
            return report

        # Step 5: Layer 2 Generative Spark (Stagnation + Shift -> Time Dilation)
        if (
            variance <= 0.005
            and external_shift
            and self.cooldown_timer == 0
            and self.sprint_timer == 0
        ):
            spark_delta = min(0.0667, (hard_ceiling - self.weights["C"]) * 0.85)
            self.weights["C"] += spark_delta
            self.weights["E"] = max(self.hard_stop_floor, self.weights["E"] - spark_delta)
            self._normalize_macro_pool()
            self.sprint_timer = self.bounds["sprint_window"]
            report = self._build_report(
                "MODE_B_GENERATIVE_SPARK", "LAYER_2_ELASTICITY_BAND", 0.0, child_reports
            )
            self.telemetry_memory.append(report)
            return report

        # Step 6: Layer 1 Steady State Equilibrium
        self._rebalance_to_parity(rate=0.15)
        report = self._build_report("STEADY_STATE", "LAYER_1_CORE", 0.0, child_reports)
        self.telemetry_memory.append(report)
        return report

    def _build_report(
        self,
        mode: str,
        layer: str,
        damping: float,
        child_reports: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        shear = math.sqrt(sum((self.weights[p] - 0.3333) ** 2 for p in ["E", "B", "C"]))

        # Canonical State-Evolution Law: Psi = M * R^2
        momentum_m = self.weights["E"]
        rate_r = (self.weights["C"] / max(1e-6, self.weights["E"])) * (1.0 + 0.75 * damping)
        psi = momentum_m * (rate_r ** 2)

        slice_density = 1.0 + (shear * 4.0) + (damping * 2.5)
        if mode == "MOMENTUM_GLIDE":
            slice_density = max(0.65, 1.0 - shear * 2.0)

        is_episode_boundary = mode in {"MODE_A_HARD_STABILIZE", "HOLOGRAPHIC_QUARANTINE_RESET"}

        return {
            "regime": mode,
            "boundary_layer": layer,
            "momentum_m": round(momentum_m, 6),
            "rate_r": round(rate_r, 6),
            "psi": round(psi, 6),
            "seam_shear": round(shear, 6),
            "slice_density": round(slice_density, 6),
            "weights": {k: round(v, 6) for k, v in self.weights.items()},
            "exact_conservation_sum": round(sum(self.weights.values()), 12),
            "is_episode_boundary": is_episode_boundary,
            "depth": self.depth,
            "sub_triads": child_reports or {},
        }


class PsiSeamAnalyzer:
    """High-level timing router ingesting LLM token telemetry or neural arrays."""

    def __init__(self, profile: str = "STANDARD", ema_alpha: float = 0.25):
        self.kernel = PsiSeamKernel(profile=profile, enable_sub_triads=True)
        self.macro_normalizer = PsiSeamNormalizer(alpha=ema_alpha)
        self.micro_normalizer = PsiSeamNormalizer(alpha=0.35)
        self.in_shock_episode = False

    def _attach_curation_action(self, report: Dict[str, Any]) -> Dict[str, Any]:
        raw_cut = report["is_episode_boundary"]
        unified_cut = raw_cut and not self.in_shock_episode
        self.in_shock_episode = raw_cut
        report["unified_episode_boundary"] = unified_cut

        mode = report["regime"]
        action_map = {
            "STEADY_STATE": "STANDARD_ROLLING_WINDOW",
            "MOMENTUM_GLIDE": "COMPACTION_LOCKOUT_PRESERVE_FLOW",
            "MODE_B_GENERATIVE_SPARK": "APERTURE_EXPANSION_LINKED",
            "MODE_A_PROPORTIONAL_DAMPING": "SOFT_VISCOSITY_HOLD",
            "MODE_A_HARD_STABILIZE": (
                "UNIFIED_EPISODE_BOUNDARY_CUT" if unified_cut else "DAMPED_SHOCK_MERGE"
            ),
            "HOLOGRAPHIC_QUARANTINE_RESET": "IMMUTABLE_SEED_ROLLBACK",
        }
        report["curation_action"] = action_map.get(mode, "STANDARD_ROLLING_WINDOW")
        return report

    def process_llm_step(
        self,
        tokens_per_sec: float,
        mean_token_prob: float,
        token_entropy: float,
        reasoning_variance: float = 0.05,
        task_shift: bool = False,
        seam_perturbation: float = 0.0,
    ) -> Dict[str, Any]:
        """Ingests live LLM token generation telemetry and returns Psi = M * R^2 gating."""
        norm_weights = self.macro_normalizer.normalize_triad(
            tokens_per_sec, mean_token_prob, token_entropy
        )
        report = self.kernel.step(
            raw_weights=norm_weights,
            variance=reasoning_variance,
            external_shift=task_shift,
            seam_perturbation=seam_perturbation,
        )
        return self._attach_curation_action(report)

    def process_neural_epoch(
        self,
        eeg_window: Any,
        sub_windows: Optional[List[Any]] = None,
        external_shift: bool = False,
    ) -> Dict[str, Any]:
        """Ingests a 1D or 2D EEG/LFP numpy array (requires `pip install psiseam[neural]`)."""
        if np is None:
            raise ImportError("numpy is required for process_neural_epoch(). Install via `pip install numpy`.")

        flat = eeg_window.flatten()
        rms_energy = float(np.sqrt(np.mean(flat ** 2))) + 1e-6
        diff_signal = np.diff(flat)
        innovation_entropy = float(np.std(diff_signal) / rms_energy)
        coherence = float(1.0 / (1.0 + innovation_entropy))
        variance = float(np.var(diff_signal))

        micro_packets: Dict[str, List[Dict[str, Any]]] = {"C": []}
        if sub_windows:
            for sw in sub_windows:
                s_flat = sw.flatten()
                s_rms = float(np.sqrt(np.mean(s_flat ** 2))) + 1e-6
                s_ent = float(np.std(np.diff(s_flat)) / s_rms)
                s_coh = float(1.0 / (1.0 + s_ent))
                m_weights = self.micro_normalizer.normalize_triad(s_rms, s_coh, s_ent)
                micro_packets["C"].append(
                    {
                        "raw_weights": m_weights,
                        "variance": float(np.var(np.diff(s_flat))),
                        "external_shift": external_shift,
                    }
                )

        norm_weights = self.macro_normalizer.normalize_triad(
            rms_energy, coherence, innovation_entropy
        )
        report = self.kernel.step(
            raw_weights=norm_weights,
            variance=variance,
            external_shift=external_shift,
            micro_packets=micro_packets if sub_windows else None,
        )
        return self._attach_curation_action(report)
