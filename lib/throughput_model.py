"""Calibrated conversion from simulated SINR dB to practical Mbps.

The Sionna radio-map value is useful as a relative link-quality score, but it
should not be interpreted as direct application throughput. This model anchors
one simulated LOS value to one measured/expected real throughput, then applies
Sionna's dB delta relative to that anchor before using Shannon capacity.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import math


@dataclass(frozen=True)
class ThroughputCalibration:
    """Parameters for calibrated mmWave goodput estimation."""

    bandwidth_hz: float = 2.16e9
    sim_los_baseline_db: float = 50.0
    los_throughput_mbps: float = 942.0
    ethernet_cap_mbps: float = 942.0
    db_delta_scale: float = 1.0
    min_mbps: float = 0.0

    def effective_los_sinr_db(self) -> float:
        """Return the real effective SINR that gives the LOS throughput target."""
        return throughput_to_sinr_db(self.los_throughput_mbps, self.bandwidth_hz)

    def calibrated_sinr_db(self, sim_sinr_db: float) -> float:
        """Map simulated dB to effective real dB using the LOS calibration point."""
        sim_delta_db = (float(sim_sinr_db) - self.sim_los_baseline_db) * self.db_delta_scale
        return self.effective_los_sinr_db() + sim_delta_db

    def calibrated_mbps(self, sim_sinr_db: float) -> float:
        """Convert simulated SINR dB to capped practical throughput in Mbps."""
        effective_db = self.calibrated_sinr_db(sim_sinr_db)
        mbps = shannon_throughput_mbps(effective_db, self.bandwidth_hz)
        mbps = min(float(self.ethernet_cap_mbps), mbps)
        return max(float(self.min_mbps), mbps)


DEFAULT_THROUGHPUT_MODEL = ThroughputCalibration()


def throughput_to_sinr_db(throughput_mbps: float, bandwidth_hz: float) -> float:
    """Inverse Shannon: Mbps over bandwidth to required effective SINR in dB."""
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be positive.")
    if throughput_mbps <= 0:
        return float("-inf")
    spectral_efficiency = (float(throughput_mbps) * 1e6) / float(bandwidth_hz)
    gamma_linear = (2.0 ** spectral_efficiency) - 1.0
    return linear_to_db(gamma_linear)


def shannon_throughput_mbps(sinr_db: float, bandwidth_hz: float) -> float:
    """Shannon capacity in Mbps for an effective SINR and channel bandwidth."""
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be positive.")
    if not math.isfinite(float(sinr_db)):
        return 0.0
    gamma_linear = db_to_linear(sinr_db)
    throughput_bps = float(bandwidth_hz) * math.log2(1.0 + gamma_linear)
    return throughput_bps / 1e6


def db_to_linear(value_db: float) -> float:
    """Convert dB to linear power ratio."""
    return 10.0 ** (float(value_db) / 10.0)


def linear_to_db(value_linear: float) -> float:
    """Convert linear power ratio to dB."""
    value_linear = float(value_linear)
    if value_linear <= 0.0:
        return float("-inf")
    return 10.0 * math.log10(value_linear)


def calibrated_throughput_mbps(
    sim_sinr_db: float,
    calibration: ThroughputCalibration = DEFAULT_THROUGHPUT_MODEL,
) -> float:
    """Convenience wrapper around the default calibrated model."""
    return calibration.calibrated_mbps(sim_sinr_db)


def format_mbps(value_mbps: float) -> str:
    """Format Mbps for compact UI display."""
    value = float(value_mbps)
    if value >= 100.0:
        return f"{value:.0f} Mbps"
    if value >= 10.0:
        return f"{value:.1f} Mbps"
    return f"{value:.2f} Mbps"


def _main() -> int:
    parser = argparse.ArgumentParser(description="Convert simulated Sionna SINR dB to calibrated Mbps.")
    parser.add_argument("sinr_db", type=float, help="Simulated SINR/quality value in dB.")
    parser.add_argument("--sim-los-db", type=float, default=DEFAULT_THROUGHPUT_MODEL.sim_los_baseline_db)
    parser.add_argument("--bandwidth-hz", type=float, default=DEFAULT_THROUGHPUT_MODEL.bandwidth_hz)
    parser.add_argument("--los-mbps", type=float, default=DEFAULT_THROUGHPUT_MODEL.los_throughput_mbps)
    parser.add_argument("--cap-mbps", type=float, default=DEFAULT_THROUGHPUT_MODEL.ethernet_cap_mbps)
    args = parser.parse_args()

    calibration = ThroughputCalibration(
        bandwidth_hz=args.bandwidth_hz,
        sim_los_baseline_db=args.sim_los_db,
        los_throughput_mbps=args.los_mbps,
        ethernet_cap_mbps=args.cap_mbps,
    )
    mbps = calibration.calibrated_mbps(args.sinr_db)
    print(f"{mbps:.2f} Mbps")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
