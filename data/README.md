# Data

The monthly precipitation and temperature records of the seven stations used in the paper were obtained
from the Turkish State Meteorological Service (MGM, Meteoroloji Genel Müdürlüğü). Under MGM's terms
of use they cannot be redistributed, so they are not part of this repository. They can be requested
from MGM (https://www.mgm.gov.tr).

| Code | Station | Region |
|---|---|---|
| 17030 | Samsun | Black Sea |
| 17056 | Tekirdağ | Marmara |
| 17100 | Iğdır | Eastern Anatolia |
| 17128 | Ankara | Central Anatolia |
| 17220 | İzmir | Aegean |
| 17270 | Şanlıurfa | South-eastern Anatolia |
| 17300 | Antalya | Mediterranean |

`stations.csv` (code, latitude, longitude, name) is included; the latitude enters the Thornthwaite PET.

Expected file per station: `<code>_<Name>.csv`, e.g. `17030_Samsun.csv`, with columns `Year`, `Month`,
`P` (monthly total precipitation, mm) and `T` (monthly mean temperature, °C) for January 1950 to
December 2024 (900 rows). The preparation steps applied to the MGM records before this point are
described in the main README and in Section 2.1 of the paper.

To test the code without the MGM data, generate synthetic files with `python3 tools/make_synthetic_data.py`.
