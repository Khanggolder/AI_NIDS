# Source Holdout Plan

- Total SourceFile: 8
- Total train rows: 1,761,542

## Source Summary

| SourceFile | rows | benign_rows | attack_rows | unique_attack_labels |
| --- | --- | --- | --- | --- |
| Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 155974 | 66366 | 89608 | 1 |
| Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 148031 | 84976 | 63055 | 1 |
| Friday-WorkingHours-Morning.pcap_ISCX.csv | 126034 | 124675 | 1359 | 1 |
| Monday-WorkingHours.pcap_ISCX.csv | 351409 | 351409 | 0 | 0 |
| Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 171258 | 171233 | 25 | 1 |
| Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 109413 | 107925 | 1488 | 3 |
| Tuesday-WorkingHours.pcap_ISCX.csv | 286935 | 280485 | 6450 | 2 |
| Wednesday-workingHours.pcap_ISCX.csv | 412488 | 277077 | 135411 | 5 |

## Folds With BENIGN And ATTACK

- Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
- Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
- Friday-WorkingHours-Morning.pcap_ISCX.csv
- Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
- Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
- Tuesday-WorkingHours.pcap_ISCX.csv
- Wednesday-workingHours.pcap_ISCX.csv

## BENIGN-Only Folds

- Monday-WorkingHours.pcap_ISCX.csv

## Unseen Attack Labels By Holdout Source

- Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv: DDoS (89,608 rows)
- Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv: PortScan (63,055 rows)
- Friday-WorkingHours-Morning.pcap_ISCX.csv: Bot (1,359 rows)
- Monday-WorkingHours.pcap_ISCX.csv: None
- Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv: Infiltration (25 rows)
- Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv: Web Attack - Brute Force (1,028 rows), Web Attack - Sql Injection (12 rows), Web Attack - XSS (448 rows)
- Tuesday-WorkingHours.pcap_ISCX.csv: FTP-Patator (4,191 rows), SSH-Patator (2,259 rows)
- Wednesday-workingHours.pcap_ISCX.csv: DoS GoldenEye (7,224 rows), DoS Hulk (120,769 rows), DoS Slowhttptest (3,685 rows), DoS slowloris (3,728 rows), Heartbleed (5 rows)

## Notes

- This is only an experiment design analysis.
- No source-holdout model has been trained.
- Validation and test are not used.
- SourceFile is only used to split groups, not as a training feature.
