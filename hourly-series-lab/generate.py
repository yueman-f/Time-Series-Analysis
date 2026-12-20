"""Rebuild the hourly panel using only a fixed seed and calendar rules."""
from pathlib import Path

import numpy as np
import pandas as pd

ZONE = "America/New_York"


def generate():
    rng = np.random.default_rng(8193)
    index = pd.date_range("2032", "2034", freq="h", tz=ZONE, inclusive="left")
    local = index.tz_localize(None)
    h = index.hour.to_numpy()
    d = pd.factorize(local.normalize())[0]
    n = len(index)
    a = 2 * np.pi * (index.day_of_year.to_numpy() - 1) / np.where(index.is_leap_year, 366, 365)
    weekday = index.day_of_week.to_numpy() < 5
    after = local >= "2032-05-01"

    def noise(size, rho):
        e = rng.standard_normal(size)
        for i in range(1, size):
            e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * e[i]
        return e

    def bump(center, width):
        return np.exp(-0.5 * ((h - center) / width) ** 2)

    # X varies on three time scales. Clusters of volatile days widen its tails.
    days = d[-1] + 1
    scale = 0.8 + 0.4 * np.sin(a) + 0.7 * (noise(days, .86)[d] > 1)
    level = 5 + 1.5 * np.sin(a) - .85 * np.cos(2 * a) + .002 * d
    x = np.maximum(.15, level + scale * noise(days, .56)[d] +
                   1.8 * bump(13, 3) - .6 * bump(2, 2) + .3 * noise(n, .6))

    # A shared shift and opposite deviations within a constrained sum.
    pair = np.round((13 + 7 * (index.year == 2033) + 1.3 * np.cos(a)
                     + 1.1 * noise(n, .96)) * 20) / 20
    y = np.round(.46 * pair + 1.05 * noise(n, .90), 3)
    z = pair - y

    # W has two local maxima and an abrupt change of scale.
    w = (.5 + (1.4 + 3.0 * weekday) * bump(8, 1.4)
         + (4.6 - .45 * weekday + .15 * x) * bump(19.4 - .8 * np.cos(a), 1.6)
         - .14 * x * bump(14, 2) + .65 * noise(n, .74))
    w = np.maximum(0, w) * np.where(local < "2032-09-16 17:00", 2.6, .83)
    r = np.maximum(0, .25 + .55 * noise(n, .8))
    r[(local >= "2032-03-21 07:00") & (local < "2032-03-21 13:00")] += 44
    r[(local >= "2032-07-06") & (local < "2032-07-12")] = 0
    s = np.where(after, np.nan, 0.)

    # A persistent latent component makes lag availability consequential.
    quiet = (index.day == 1) & (index.month % 3 == 0)
    work = weekday & ~quiet
    b = noise(n, .987)
    u = (10 + 6 * after + 2.1 * work - .54 * x - .28 * y
         + 2.3 * bump(10, 2) + 1.4 * b + .22 * noise(n, .5))
    v = (19 - 4.5 * after - .36 * z + 2.4 * work + 2 * bump(18, 3)
         + 1.2 * np.cos(a) + b + .27 * noise(n, .45))
    u = np.maximum(.1, np.where(after, u, np.round(u * 20) / 20))
    v = np.maximum(.1, v)
    stuck = local.normalize() == "2033-11-17"
    u[stuck] = .42
    v[stuck] = 0

    frame = pd.DataFrame(dict(X=x, Y=y, Z=z, U=u, V=v, W=w, R=r, S=s), index=local)
    # A wall-clock export pads skipped hours and repeats folded hours in order.
    missing = pd.date_range(local[0], local[-1], freq="h").difference(local)
    pad = pd.DataFrame(np.nan, columns=frame.columns, index=missing)
    return pd.concat([frame, pad]).sort_index(kind="stable").rename_axis("timestamp").round(3)


if __name__ == "__main__":
    generate().to_csv(Path(__file__).with_name("mini.csv"), lineterminator="\n")
