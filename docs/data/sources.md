# Data sources

Where each loader downloads from. Every file is pinned by a revision and a checksum (MD5 or SHA-256) in its
dataset metadata file.

| Source | Loader | Files | Revision |
|---|---|---|---|
| UCR, UEA, TSER (tsml) | `tsml` | `<name>_TRAIN.ts` and `<name>_TEST.ts` from the Zenodo record of the dataset | Zenodo record id |
| TSB-AD | `tsbad` | `TSB-AD-U.zip`, `TSB-AD-M.zip` from thedatum.org, evaluation lists from GitHub | TSB-AD commit 303dffb |
| TSSB | `tssb` | `tssb.csv.zip` from GitHub | commit e0c7a1f |
| HAS | `has` | `has2023_master.csv.zip` from GitHub | pinned commit |
| TCPD | `tcpd` | built locally (below), `annotations.json` from TCPDBench | TCPD commit e8f19a3 |
| Monash | `monash` | `<name>_TRAIN.ts` and `<name>_TEST.ts` from the Zenodo record of the dataset | Zenodo record id |
| GIFT-Eval | `gifteval` | one Arrow file per configuration from Hugging Face | pinned revision |

## Building TCPD

Some TCPD series come from sources that do not allow redistribution, so TCPD is built with its
own scripts at the pinned commit:

```bash
git clone https://github.com/alan-turing-institute/TCPD && cd TCPD
git checkout e8f19a3635e3b7f1a8aff59ce7f4d9bea17525c0
make export
cp export/*.json "$MTSEB_DATA/tcpd/"
```

MTSEB then checks every JSON file against the MD5 list in its metadata, copied from TCPD's
`checksums.json`.
