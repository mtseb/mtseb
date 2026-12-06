# Segmentation

Data: TSSB (75 series, one annotation each, window length given), TCPD (5 annotators per
series) and HAS (250 smartphone recordings, six motion channels: accelerometer and magnetometer).

For each series:

1. Window = the length TSSB gives; otherwise 2 x the period of channel 0 (as in Anomaly),
   clipped to 16-512 points. Stride = window / 8.
2. Encode all windows.
3. Change curve: at each window start t, the cosine distance between the mean vector of the 5
   windows that end at or before t and the mean vector of the 5 windows that start at t.
4. k = the number of annotated change points (the median over annotators, so TSSB and HAS use
   their single annotation). The k highest peaks, each at least one window from the others,
   are the predicted change points.

Scores per series: **Covering** (main) and F1, both TCPDBench's definitions against all
annotators. F1 margin: 1% of the series length for TSSB and HAS, 5 points for TCPD (its
protocol); the margin is written in each dataset's metadata. Tests check both scores against
TCPDBench's own code. The dataset score is the mean over its series.

Leakage note: TSSB is built from UCR series.
