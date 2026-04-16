ATENEA 36
Huawei ICT Innovation Competition 2025-2026
VOID Technologies - Ecuador

================================================================================
IMPORTANT: THIS IS A REAL PRODUCTION SYSTEM, NOT A DEMO
================================================================================

Atenea 36 is not a prototype built for this competition. It is an industrial
control system that has been running continuously since January 2026 in an
active manufacturing facility in Ecuador. The hardware manages 5 compressed air
compressors that supply an entire production line. If the system fails, the
production line stops.

The data in this repository was captured by real sensors on real machines.
The anomalies the MindSpore model detects are real electrical events that
happened at the facility. Nothing in this dataset was simulated, generated,
or manually inserted.

This project was submitted to the Huawei ICT Innovation Competition because
the migration to Huawei Cloud solved real operational problems that the
previous stack (Google Cloud / Firebase) could not address.

================================================================================
LIVE DEMO AND ACCESS
================================================================================

The dashboard is publicly accessible at:

    http://122.8.183.62:8501

There are two ways to use it:

1. WITH LIVE DATA (requires GaussDB to be running)

   The full stack connects the physical hardware in real time to a GaussDB
   database on Huawei Cloud. When GaussDB is active, the dashboard loads
   live data directly from the cloud database.

   GaussDB is currently STOPPED to avoid unnecessary costs. The instance
   runs at approximately $0.80/hour and was paused after the competition
   submission period to preserve the remaining cloud budget. It will be
   reactivated for the live presentation on the day of the Regional Final.

   To request a live demonstration with real-time data, contact the team
   in advance so GaussDB can be started before the session.

2. WITHOUT LIVE DATA (works right now, no cost)

   The dashboard includes a CSV fallback mode that works without GaussDB.
   To test it immediately:

   a) Open http://122.8.183.62:8501
   b) In the left sidebar, select "CSV (fallback)"
   c) Upload the file 16_04AT.csv included in this repository
   d) All dashboard tabs will load with the full historical dataset
   e) Navigate to the "IA MindSpore" tab to see the anomaly detection results

   This is the recommended way to verify reproducibility without any
   infrastructure dependencies.

================================================================================
ABOUT THE DATASET
================================================================================

File: 16_04AT.csv
Records: 38,146
Period: January 22, 2026 to April 16, 2026 (85 days)
Sampling interval: every 2 minutes
Origin: Huawei IoTDA ingestion from Atenea 36 hardware via MQTT TLS

Column reference:

    Column          Type      Description
    --------------- --------- -----------------------------------------------
    Fecha           date      measurement date (YYYY-MM-DD)
    Hora            time      measurement time (HH:MM:SS)
    FechaISO        datetime  ISO 8601 combined timestamp
    HoraDT          datetime  parsed datetime used as primary key in GaussDB
    PSI             float     compressed air pressure in the network (PSI)
    Modo            int       controller mode: 1=automatic, 0=manual, 10=off
    BKt             int       backup compressor flag (0=off, 1=on)
    OFFgen          int       general shutoff flag (0=normal, 1=shutdown)
    ConsumoA        float     current draw of compressor A (Amperes)
    ConsumoB        float     current draw of compressor B (Amperes)
    ConsumoC        float     current draw of compressor C (Amperes)
    ConsumoD        float     current draw of compressor D (Amperes)
    ConsumoE        float     current draw of compressor E (Amperes)
    ConsumoTotal    float     accumulated energy counter from power meter (Wh)

Typical operating ranges observed in the data:

    PSI: 109 to 124 (target band: 110 to 125)
    ConsumoA: 85 to 95 A when active, 0 when off
    ConsumoB: 85 to 95 A when active, 0 when off
    ConsumoC: 35 to 95 A (came online partway through the period)
    ConsumoD: 78 to 85 A when active, 0 when off
    ConsumoE: 150 to 160 A when active, 0 when off

The dataset captures a real operational shift during the period: compressor C
was offline (0 A) for the first several weeks and gradually came into service.
This kind of real-world complexity does not appear in synthetic datasets.

================================================================================
CONFIDENTIALITY NOTICE
================================================================================

This dataset is the property of VOID Technologies and the industrial facility
that operates Atenea 36. It is shared here only because the Huawei ICT
Competition Regional Final rules require a partial dataset to allow judges
to verify reproducibility.

Conditions of access:

    - For competition evaluation purposes only
    - May not be redistributed, republished, or shared on any other platform
    - May not be used for any commercial purpose
    - May not be used to reverse-engineer the facility's operations, production
      schedules, energy consumption patterns, or compressor configuration
    - VOID Technologies retains full ownership of the data

The complete database resides in a private GaussDB instance on Huawei Cloud
(Region: LA-Mexico City2, VPC: 192.168.0.0/16, private IP: 192.168.0.54:8000).
That instance is not publicly accessible. This partial CSV is the minimum
disclosure required to satisfy the competition rules.

Sharing this file does not waive any proprietary or intellectual property rights.

================================================================================
HUAWEI CLOUD STACK
================================================================================

All five services run in the same private VPC (192.168.0.0/16) in the
LA-Mexico City2 region, which was selected for its geographic proximity
to Ecuador.

    Service          Role in the system
    ---------------- -------------------------------------------------------
    IoTDA            Receives MQTT TLS telemetry from hardware on port 8883.
                     Maintains Device Shadow (state available even when
                     hardware is offline). Triggers FunctionGraph via
                     Data Forwarding Rules on every incoming message.
                     Handles bidirectional communication: telemetry up,
                     control commands down, latency under 2 seconds.

    GaussDB          Stores all historical records with full SQL support.
    (openGauss 5.0)  Allows percentile queries, time-series aggregations,
                     and pattern analysis that were impossible with the
                     previous Firestore NoSQL database. Unique index on
                     HoraDT prevents duplicate records. Shares the VPC
                     with ECS so communication has no egress cost.

    ECS              Runs two permanent services: the bidirectional bridge
    (Ubuntu 22.04)   between Firebase and IoTDA (puente-atenea.service),
                     and the Streamlit dashboard on port 8501. Both are
                     configured with systemd Restart=always. Connects to
                     GaussDB via private IP. Public IP: 122.8.183.62.

    FunctionGraph    Serverless function triggered by IoTDA on every
                     hardware report. Writes the incoming telemetry to
                     GaussDB. No dedicated server required. 624 successful
                     invocations were recorded during the testing period.

    DCS Redis        Caches the current device state under the key
                     atenea:current with a 300-second TTL. The dashboard
                     reads from Redis for the real-time panel instead of
                     querying GaussDB on every refresh, which would be
                     too slow for a 1-second update interval.

    ModelArts        Used to train the MindSpore LSTM Autoencoder on
                     Ascend hardware. The trained model (atenea_model.ckpt)
                     was exported and deployed on the ECS for inference.

Data flow:

    [Hardware] -> MQTT TLS -> [IoTDA] -> Data Forwarding -> [FunctionGraph]
                                  |                               |
                            Device Shadow                    [GaussDB]
                                  |                               |
                            [DCS Redis] <------------------------/
                                  |
                             [ECS :8501]
                                  |
                       [MindSpore Inference]
                       atenea_model.ckpt

================================================================================
THE MINDSPORE ANOMALY DETECTION MODEL
================================================================================

Model type: LSTM Autoencoder (unsupervised)
Framework: MindSpore 2.0
Training platform: Huawei ModelArts, Ascend CPU
Training data: 38,131 sliding windows of 15 timesteps (30 minutes each)
Input features: PSI, ConsumoA, ConsumoB, ConsumoC, ConsumoD, ConsumoE (6 vars)

Architecture:

    Layer           Config
    --------------- ------------------------------------------
    Encoder LSTM    input=6, hidden=32, batch_first=True
    Encoder Dense   in=32, out=8 (latent space)
    Decoder Dense   in=8, out=32
    Decoder LSTM    input=32, output=6, batch_first=True

    Optimizer: Adam, learning rate 0.001
    Loss function: Mean Squared Error
    Batch size: 64
    Epochs: 20

How it works:

    The model learns to reconstruct sequences of normal compressor behavior.
    When it encounters a sequence it has not seen before (an anomaly), the
    reconstruction error (MSE) is high. Any window with MSE above the p95
    threshold of the training set is flagged as an anomaly.

    This approach requires no labeled data. The model was trained entirely
    on historical records without any manual annotation.

Training results:

    Epoch       Loss
    --------    --------
    01/20       0.012080
    05/20       0.003055
    10/20       0.002077
    15/20       0.002038
    20/20       0.002020  (converged)

    Anomaly threshold (p95):  0.004758
    Anomalies detected:       313
    Percentage of time:       10.4%

The 313 anomalies correspond primarily to sudden drops in ConsumoA from its
normal operating range of 85-95 A down to 38-67 A. These are real events
visible in the raw CSV data. The MindSpore model identifies them automatically
without any threshold tuning or rule definition.

================================================================================
HOW TO REPRODUCE
================================================================================

Requirements:
    Python 3.7 or higher
    Ubuntu 22.04 (recommended, tested environment)
    Minimum 2 GB RAM (4 GB recommended)
    Swap space recommended if RAM is limited

Step 1: Install dependencies

    pip install mindspore -i https://pypi.tuna.tsinghua.edu.cn/simple
    pip install pandas numpy streamlit plotly psycopg2-binary scikit-learn \
        -i https://pypi.tuna.tsinghua.edu.cn/simple

    Note: MindSpore must be installed from the Tsinghua mirror because the
    default PyPI mirror times out in some regions. This is how it was
    installed both on ModelArts and on the production ECS.

Step 2: Train the model (optional, pre-trained files are included)

    python atenea_train.py

    Expected output:
        Registros cargados: 38146
        Shape: (38131, 15, 6)
        Epoch 20/20 - Loss: 0.002020
        Umbral anomalia (p95): 0.004758

    Output files: atenea_model.ckpt, col_min.npy, col_max.npy, threshold.npy

    If you skip this step, use the pre-trained files included in the
    repository. The results will be identical.

Step 3: Run the dashboard

    streamlit run atenea_app.py --server.port 8501 --server.address 0.0.0.0

    Then open http://localhost:8501 in your browser.

    In the sidebar, select "CSV (fallback)" and upload 16_04AT.csv.
    The dashboard will load all historical data and all AI modules.
    Go to the "IA MindSpore" tab to see the anomaly detection output.

================================================================================
FILES IN THIS REPOSITORY
================================================================================

    File                              Description
    --------------------------------  ------------------------------------------
    atenea_app.py                     Main dashboard (Streamlit, 7 tabs)
    atenea_train.py                   MindSpore training script
    atenea_model.ckpt                 Pre-trained model weights
    col_min.npy                       Normalization minimums (saved at training)
    col_max.npy                       Normalization maximums (saved at training)
    threshold.npy                     Anomaly threshold value (0.004758)
    16_04AT.csv                       Real industrial dataset (see notice above)
    Atenea36_ICT_Innovation.pptx      Competition presentation slides
    README.md                         This file

================================================================================
VOID Technologies - Ecuador - Huawei ICT Innovation 2025-2026
================================================================================
