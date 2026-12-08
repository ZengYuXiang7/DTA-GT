"""dta-gt-q0: directed dta-gt with q=0 Magnetic Laplacian PE."""

from models.registry import register_model
from torch import Tensor

from models.dta_gt import Net as DTAGTNet


@register_model("dta-gt-q0")
class Net(DTAGTNet):
    """Keep directed dta-gt unchanged except reading q=0 PE from dir_pe_ml2."""

    def _add_pe(self, x: Tensor, sample) -> Tensor:
        if "dir_pe_ml2" not in sample:
            raise KeyError("dta-gt-q0 requires sample['dir_pe_ml2']")
        pe = self.ml_encoder(sample["dir_pe_ml2"][..., :self.pe_k, :])
        return x + pe


__all__ = ["Net"]
