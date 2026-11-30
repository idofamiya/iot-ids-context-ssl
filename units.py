"""Unit sanity check for candidate shared features: sample rows from each flow dataset."""
import os
import numpy as np, pandas as pd, pyarrow.parquet as pq
D = os.path.expanduser('~/datasets/')
SPEC = {
    'UNSW-NB15': dict(dur='dur', sp='Spkts', dp='Dpkts', sb='sbytes', db='dbytes', proto='proto', state='state'),
    'BoT-IoT': dict(dur='dur', sp='spkts', dp='dpkts', sb='sbytes', db='dbytes', proto='proto', state='state'),
    'IoT-23': dict(dur='duration', sp='orig_pkts', dp='resp_pkts', sb='orig_ip_bytes', db='resp_ip_bytes',
                   proto='proto', state='conn_state', pb='orig_bytes'),
    'MQTT-IoT-IDS2020_biflow': dict(sp='fwd_num_pkts', dp='bwd_num_pkts', sb='fwd_num_bytes', db='bwd_num_bytes',
                                    proto='proto', fmi='fwd_mean_iat', bmi='bwd_mean_iat', fmx='fwd_max_iat',
                                    fminl='fwd_min_pkt_len'),
}
rng = np.random.default_rng(0)
for name, s in SPEC.items():
    pf = pq.ParquetFile(D + name + '.parquet')
    groups = sorted(rng.choice(pf.metadata.num_row_groups, size=min(6, pf.metadata.num_row_groups), replace=False))
    cols = list(dict.fromkeys(list(s.values()) + ['is_attack', 'label']))
    df = pd.concat([pf.read_row_group(int(g), columns=cols).to_pandas() for g in groups])
    df = df.sample(min(len(df), 300_000), random_state=0)
    print(f'===== {name}  ({len(df):,} sampled rows from {len(groups)} row groups)')
    print(' proto:', df[s['proto']].value_counts().head(6).to_dict())
    if 'state' in s:
        print(' state:', df[s['state']].value_counts().head(10).to_dict())
    for k in ['dur', 'sp', 'dp', 'sb', 'db']:
        if k in s:
            v = pd.to_numeric(df[s[k]], errors='coerce')
            print(f' {k:3s} {s[k]:15s} nan={v.isna().mean():.3f} q01/50/99/max={v.quantile(.01):.4g}/{v.median():.4g}/'
                  f'{v.quantile(.99):.4g}/{v.max():.4g}')
    sp = pd.to_numeric(df[s['sp']], errors='coerce'); sb = pd.to_numeric(df[s['sb']], errors='coerce')
    tcp = df[s['proto']].astype(str).str.lower().isin(['tcp', '6', '6.0'])
    m = (sb / sp)[(sp > 0) & tcp]
    print(f' src bytes/pkt (TCP, pkts>0): min={m.min():.4g} q01={m.quantile(.01):.4g} median={m.median():.4g}  '
          f'(>=40 means IP-level incl. headers)')
    print(f' src pkts == 0 share: {(sp == 0).mean():.3f};  dst pkts == 0 share: {(pd.to_numeric(df[s["dp"]], errors="coerce") == 0).mean():.3f}')
    if 'pb' in s:
        print(' orig_bytes (payload) median:', pd.to_numeric(df[s['pb']], errors='coerce').median())
    if 'fmi' in s:
        span = df[s['fmi']] * (df[s['sp']] - 1)
        print(f' MQTT fwd_mean_iat q50/q99={df[s["fmi"]].median():.4g}/{df[s["fmi"]].quantile(.99):.4g}; '
              f'fwd span (mean_iat*(n-1)) q50/q99={span.median():.4g}/{span.quantile(.99):.4g}; '
              f'fwd_max_iat q50={df[s["fmx"]].median():.4g}; fwd_min_pkt_len q01/q50={df[s["fminl"]].quantile(.01):.4g}/{df[s["fminl"]].median():.4g}')
