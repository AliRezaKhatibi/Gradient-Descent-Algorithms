"""Small, composable learning-rate schedules (zero-based step indices)."""
import math


def schedule(kind, lr, *, total=100, gamma=0.95, interval=10, warmup=10, minimum=0.):
    if kind not in {"constant", "step", "exponential", "cosine", "warmup"}:
        raise ValueError("unknown schedule")
    if not 0 <= minimum <= lr or lr <= 0 or total < 1 or interval < 1 or warmup < 1 or not 0 < gamma <= 1:
        raise ValueError("invalid schedule parameters")

    def value(i):
        if i < 0:
            raise ValueError("negative step")
        if kind == "step":
            return max(minimum, lr*gamma**(i//interval))
        if kind == "exponential":
            return max(minimum, lr*gamma**i)
        if kind == "cosine":
            return minimum + (lr-minimum)*(1+math.cos(math.pi*min(i,total)/total))/2
        if kind == "warmup":
            return max(minimum, lr*min((i+1)/warmup,1))
        return lr
    return value
