"""Evaluation protocols."""
from . import cross_dataset, daghar_lodo, placement, scarcity, subject_split, within_dataset

PROTOCOLS = {m.NAME: m for m in (cross_dataset, within_dataset, daghar_lodo, scarcity, subject_split, placement)}
