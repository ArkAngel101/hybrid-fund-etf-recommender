# Problem Framing

**Author:** Guanglei · **Budget:** ~150 words

<!-- Draft from the data_v1 run, 21 Oct. Owner please edit freely. -->

A retail brokerage wants to suggest mutual funds and ETFs to investors who already hold a
portfolio. The domain differs from the familiar ratings setting in three ways that change the
design rather than decorate it. Feedback is implicit: an investor never rates a fund, and we
observe only holdings, purchases and watchlist adds, which we weight 1.0, 0.7 and 0.4. The
catalogue is long-tailed, with 22 index funds carrying 26 percent of all interactions. And a
recommendation here is regulated advice, so a fund whose risk exceeds the investor's profile
must not be shown at all, however well it scores.

We evaluate on a shared synthetic dataset of 10,000 investors and 600 funds generated with
seed 42, with five latent risk clusters, noisy fund attributes and 60 cold-start funds. Because
we control the generator, the true cluster structure is known and held in a separate file used
only for checking, never as model input.
