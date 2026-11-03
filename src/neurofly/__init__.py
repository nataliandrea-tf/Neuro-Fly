"""NeuroFly: agente de navegación cuya red neuronal hereda la topología del conectoma de Drosophila."""
from .connectome import Subgraph, SubgraphConfig, fetch_subgraph, synthetic_subgraph
from .graph import build_graph, structural_stats, degree_preserving, erdos_renyi
from .model import ConnectomeRNN
from .env import FlyArena2D

__version__ = "0.1.0"
