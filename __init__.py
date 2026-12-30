"""sixgphy -- Bit-true 6G PHY processing block reference library (5G NR TS 38.211/38.212 baseline)."""
__version__ = "0.1.2"
import os
import sys

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from CRC import CRC
from Segmentation import SegInfo, Segmentation
from LDPC import LDPC
from RateMatching import RateMatching
from BitInterleaver import BitInterleaver
from Concatenation import Concatenation
from Scrambling import Scrambling
from Modulation import Modulation
from HARQ import HARQ
from PolarInterleaver import PolarInterleaver
from Polar import Polar
from PolarRateMatching import PolarRateMatching
from SmallBlockCode import SmallBlockCode
from PBCHInterleaver import PBCHInterleaver
from LayerMapping import LayerMapping
from TransformPrecoding import TransformPrecoding
from Precoding import Precoding
from ReferenceSignals import ReferenceSignals
from REMapping import REMapping
from UCIMultiplexing import UCIMultiplexing
from MIMOConfig import MIMOConfig
from OFDM import OFDM
from FixedPoint import FixedPoint
from AnalogFrontEnd import AnalogFrontEnd
from HexVectors import HexVectors
from PipelineRunner import StageTap, PipelineRunner

__all__ = [
    "CRC",
    "SegInfo",
    "Segmentation",
    "LDPC",
    "RateMatching",
    "BitInterleaver",
    "Concatenation",
    "Scrambling",
    "Modulation",
    "HARQ",
    "PolarInterleaver",
    "Polar",
    "PolarRateMatching",
    "SmallBlockCode",
    "PBCHInterleaver",
    "LayerMapping",
    "TransformPrecoding",
    "Precoding",
    "ReferenceSignals",
    "REMapping",
    "UCIMultiplexing",
    "MIMOConfig",
    "OFDM",
    "FixedPoint",
    "AnalogFrontEnd",
    "HexVectors",
    "StageTap",
    "PipelineRunner",
]
