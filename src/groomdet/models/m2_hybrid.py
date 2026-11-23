"""M2 (proposed): M1 conversation embedding + BF-PSR behavioral features + linear SVM.

The behavioral features are computed from the observed prefix only and are
standardized together with the embedding. ``drop_shortcuts=True`` gives the
shortcut-check variant without start time and number of participants
(Section 3.7, Table 3.5).

If the M1 run with the same dataset, regime, rho, and seed already saved its
encoder, M2 reuses it, so M1 and M2 differ only in the added features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..features.behavioral import behavioral_matrix
from ..prefix import prefix_messages
from ..utils import get_logger
from .m1_contrastive import ContrastiveSVM

log = get_logger(__name__)


class HybridSVM(ContrastiveSVM):
    name = "m2"

    def __init__(self, cfg, seed=42, workdir=None, drop_shortcuts: bool = False):
        super().__init__(cfg, seed, workdir)
        self.drop_shortcuts = drop_shortcuts or cfg.get("drop_shortcuts", False)
        if self.drop_shortcuts:
            self.name = "m2_noshortcut"

    def _features(self, convs, rho):
        emb = self.embeddings(convs, rho)
        beh = behavioral_matrix([prefix_messages(c, rho) for c in convs], self.drop_shortcuts)
        # float32 so the hstack does not upcast the whole embedding matrix to float64
        # (that doubled the memory of the PAN12 test features)
        return np.hstack([emb, np.asarray(beh, dtype=np.float32)])

    def fit(self, train, val, rho_train):
        m1_dir = self.cfg.get("m1_workdir")
        encoder_path = Path(m1_dir) / "encoder" if m1_dir else None
        if encoder_path is not None and encoder_path.exists():
            log.info("Reusing M1 encoder from %s", encoder_path)
            self.encoder, self._cache = self._new_encoder(str(encoder_path)), {}
            ytr = np.array([c.label for c in train])
            yva = np.array([c.label for c in val])
            val_score, C, self.clf = self._fit_svm(self._features(train, rho_train), ytr,
                                                   self._features(val, rho_train), yva)
            self.selected = {"encoder": str(encoder_path), "C": C, "val_pr_auc": val_score,
                             "drop_shortcuts": self.drop_shortcuts}
        else:
            log.warning("No saved M1 encoder found, training a new one for M2")
            super().fit(train, val, rho_train)
            self.selected["drop_shortcuts"] = self.drop_shortcuts
