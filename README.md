# Highway ADAS
### Exploring Accessible Vision-Based Driver Assistance for Highway Safety

**An Independent High-School Engineering Project**

Computer Vision · Artificial Intelligence · Automotive Systems · Traffic Simulation · Intelligent Automation

---

## 1. Project Overview

Advanced Driver Assistance Systems (ADAS) are becoming increasingly important in modern vehicles, offering capabilities such as lane monitoring, vehicle detection, collision warnings and automated braking.

However, access to these technologies remains uneven across vehicle segments, particularly among more affordable vehicles.

This project explores the development of an experimental, modular highway ADAS architecture using accessible software technologies, computer vision and traffic simulation.

The broader objective is to investigate how camera-based perception and simulation-driven automation could contribute to more accessible driver-assistance capabilities.

The project follows a three-stage development approach:

1. **Vision-Based Perception:** Detecting and interpreting highway environments using computer vision and deep learning.
2. **Traffic Simulation and Automated Testing:** Developing controlled highway scenarios using SUMO.
3. **Perception-to-Control Integration:** Exploring the integration of visual perception with automated driver-assistance decision-making and simulated vehicle control.

The first stage has produced a functioning video-based prototype. The second is under development, while the third represents the project's longer-term direction.

---

## 2. Project Motivation

Many vehicles on the road lack advanced driver-assistance capabilities available in more expensive models.

This raises an interesting engineering question:

**Could accessible computer vision technologies and software-based automation provide a foundation for exploring affordable highway driver-assistance systems?**

Rather than attempting to develop a complete automotive system immediately, this project approaches the problem incrementally, beginning with visual perception and progressing towards simulation-based testing and automated decision-making.

The project also serves as an independent exploration of computer vision, artificial intelligence, programming and automotive engineering.

---

## 3. Development Architecture

The project is divided into three interconnected development stages.

| Stage | Component | Status |
|---|---|---|
| Part I | Computer Vision and Perception | Prototype developed |
| Part II | SUMO Traffic Simulation and Automated Testing | In progress |
| Part III | Perception and Automation Integration | Future development |

### Overall Concept

```text
             HIGHWAY ENVIRONMENT
                     |
                     v
          CAMERA / VIDEO INPUT
                     |
                     v
          COMPUTER VISION SYSTEM
             OpenCV + YOLOv8
                     |
                     v
          OBJECT TRACKING
               ByteTrack
                     |
                     v
          TRAFFIC PERCEPTION
          Lane / Vehicle / Distance
                     |
                     v
          DECISION-MAKING SYSTEM
                     |
                     v
          SIMULATED VEHICLE CONTROL
                     |
                     v
             SUMO SIMULATION
                     |
                     v
          EVALUATION AND VALIDATION
```

The diagram represents the intended long-term architecture. The complete perception-to-control integration has not yet been implemented.

---

# PART I — VISION-BASED PERCEPTION

**Status: Initial prototype developed**

## 4. Overview

The first stage focuses on developing a camera-based highway perception pipeline capable of identifying lane boundaries, detecting surrounding vehicles and estimating traffic-related information from recorded road footage.

The system uses classical computer vision techniques alongside deep-learning-based object detection and multi-object tracking.

### 4.1 Lane Detection

Lane detection is implemented using OpenCV.

The current approach incorporates:

- Trapezium-based Region of Interest (ROI).
- HLS and HSV colour filtering.
- Edge detection using Canny.
- Probabilistic Hough Line Transform.
- Line averaging and temporal smoothing.

The trapezium-shaped ROI focuses processing on the relevant road region while reducing interference from surrounding image areas.

Temporal smoothing helps maintain more consistent lane boundaries across consecutive frames.

### 4.2 Vehicle Detection

Vehicle detection uses YOLOv8 to identify vehicles appearing in the camera footage.

The system processes individual video frames and identifies detected objects through bounding boxes and confidence scores.

### 4.3 Multi-Object Tracking

ByteTrack is used to maintain object identities across consecutive frames.

This allows the system to track detected vehicles over time rather than treating every frame as an independent detection.

### 4.4 Lane Classification

The prototype estimates whether detected vehicles occupy the ego lane or adjacent lanes.

Classification uses the estimated lane boundaries and vehicle bounding-box positions.

Adjacent-lane classification is currently approximate and depends on estimated lane geometry.

### 4.5 Monocular Distance Estimation

The system experiments with estimating vehicle distance using bounding-box dimensions and assumed camera parameters.

This provides an exploratory estimate of the relative distance of detected vehicles.

The method is not calibrated and should not be interpreted as reliable physical distance measurement.

### 4.6 Time-to-Collision Estimation

The prototype also implements experimental Time-to-Collision (TTC) estimation using changes in estimated vehicle distance over time.

This is intended to investigate how relative movement could contribute to collision-risk assessment.

### 4.7 Collision-Risk Assessment

A heuristic risk-assessment component combines available vehicle information and estimated TTC to generate visual warning indicators.

These indicators are experimental outputs, not validated collision predictions.

---

## 5. Part I — Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming |
| OpenCV | Image processing and lane detection |
| NumPy | Numerical computation |
| YOLOv8 | Vehicle detection |
| ByteTrack | Multi-object tracking |

---

## 6. Preliminary Testing

The perception pipeline is being tested using recorded highway footage.

The evaluation includes different traffic and environmental conditions.

| Test | Environment | Preliminary observation |
|---|---|---|
| Video 1 | Clear highway | Lane detection and vehicle detection demonstrated |
| Video 2 | Highway traffic | Evaluation pending |
| Video 3 | Highway traffic | Evaluation pending |
| Video 4 | Rainy highway | Lane markings remained detectable; some distant ego-lane vehicles were not consistently detected |

### Initial Observation: Rainy Conditions

During preliminary testing on rainy highway footage, the lane detection component continued to identify visible lane markings.

However, vehicle detection became less reliable for certain distant ego-lane vehicles.

Potential contributing factors include reduced image contrast, rainfall, vehicle size in the image and partial visual obstruction.

This observation highlights the importance of evaluating perception systems under varying environmental conditions.

Further testing is required before drawing quantitative conclusions.

---

# PART II — TRAFFIC SIMULATION AND AUTOMATED TESTING

**Status: In progress**

## 7. Overview

The second stage explores highway traffic simulation using SUMO (Simulation of Urban MObility) and its TraCI interface.

While the first stage focuses on interpreting visual information, this component investigates vehicle interactions and automated decision-making in controlled virtual environments.

The intention is to develop repeatable traffic scenarios in which different driver-assistance behaviours can be explored without requiring physical vehicle experiments.

### 7.1 Planned Investigations

- Highway traffic generation.
- Multiple vehicle interactions.
- Vehicle spacing and relative velocity.
- Traffic density analysis.
- Collision-risk scenarios.
- Simulated speed adjustment.
- Automated braking scenarios.
- Lane-related vehicle behaviour.

### 7.2 Simulation-Based Testing

SUMO provides a controlled environment for investigating traffic scenarios under different conditions.

Potential experiments include varying vehicle speeds, traffic density and relative vehicle positions to examine how an automated system responds.

The simulation component will also provide a foundation for evaluating decision-making logic before exploring integration with the perception pipeline.

### 7.3 Technology Stack

| Technology | Application |
|---|---|
| SUMO | Traffic simulation |
| TraCI | Simulation interaction |
| Python | Simulation control and automation |

---

# PART III — PERCEPTION AND AUTOMATION INTEGRATION

**Status: Future development**

## 8. Long-Term Direction

The long-term objective is to investigate how the computer vision perception system could communicate with a simulation-based automation system.

The proposed architecture would connect environmental perception, decision-making and simulated vehicle control.

### 8.1 Proposed System Flow

```text
         RECORDED / SIMULATED CAMERA INPUT
                       |
                       v
               OPENCV PERCEPTION
                       |
             +---------+---------+
             |         |         |
             v         v         v
           LANES    VEHICLES   TRACKING
             |         |         |
             +---------+---------+
                       |
                       v
              TRAFFIC ANALYSIS
                       |
                       v
             DECISION-MAKING LOGIC
                       |
             +---------+---------+
             |         |         |
             v         v         v
          BRAKING   LANE CONTROL   SPEED
          LOGIC     SIMULATION     CONTROL
             |         |         |
             +---------+---------+
                       |
                       v
                SUMO SIMULATION
```

### 8.2 Potential Capabilities

**Automatic Emergency Braking Simulation**

Investigating whether detected vehicles and estimated closing conditions can trigger simulated braking responses.

**Lane-Centering Control**

Exploring how lane-boundary information could support simulated lateral positioning.

**Lane Departure Prevention**

Investigating whether deviations from estimated lane positions can trigger simulated corrective responses.

**Adaptive Cruise Control**

Exploring automated speed adjustments based on the relative position and movement of preceding vehicles.

**Highway Vehicle-Spacing Management**

Investigating how automated systems could maintain appropriate spacing between vehicles in simulated traffic.

These are proposed development directions, not completed or validated capabilities.

Any future implementation would initially remain within simulation. Physical vehicle control would require extensive additional engineering, independent safety validation and appropriate supervision.

---

## 9. Experimental Evaluation Plan

The project will progressively evaluate the perception and simulation components.

### Computer Vision Evaluation

- Lane detection success rate.
- Vehicle detection precision and recall.
- Multi-object tracking consistency.
- Lane classification performance.
- Distance estimation error against reference measurements.
- TTC behaviour.
- Processing performance (FPS).

### Simulation Evaluation

- Vehicle spacing.
- Relative speed.
- Simulated braking response.
- Speed adjustment behaviour.
- Lane-control behaviour.
- Performance across different traffic scenarios.

Quantitative results will only be reported after appropriate testing and measurement.

---

## 10. AI-Assisted Development and Independent Learning

This project was initiated as an independent high-school engineering exploration.

AI tools were used as supplementary resources throughout development for:

- Learning unfamiliar programming concepts and technical libraries.
- Understanding computer vision and object-tracking approaches.
- Exploring algorithm implementation strategies.
- Programming assistance and debugging.
- Investigating alternative approaches when initial implementations produced unstable results.
- Understanding technical limitations and possible improvements.

The development process involved an iterative cycle of research, implementation, execution, observation and refinement.

AI-generated suggestions and code were treated as development assistance rather than automatically accepted solutions. Implementations were executed and examined against recorded highway footage, with approaches revised when results did not meet the intended objectives.

The project reflects an independent learning process supported by AI-assisted research and programming.

---

## 11. Limitations

The current implementation is an experimental software prototype and is not a road-ready driver-assistance system.

Known limitations include:

- Monocular distance estimation is approximate and requires calibration.
- TTC estimates inherit uncertainty from distance and motion estimation.
- Collision-risk indicators are heuristic rather than validated collision probabilities.
- Lane classification depends on estimated lane geometry.
- Vehicle detection performance can deteriorate under reduced visibility.
- Performance across different road geometries and environmental conditions requires further testing.
- The perception and simulation components are not yet fully integrated.
- Automated braking and steering are not implemented in a physical vehicle.

These limitations form part of the ongoing engineering investigation.

---

## 12. Future Development

The intended development sequence is:

1. Complete testing across multiple highway recordings.
2. Improve perception performance under challenging environmental conditions.
3. Complete the SUMO highway simulation.
4. Develop repeatable automated testing scenarios.
5. Investigate perception-to-simulation communication.
6. Explore simulated braking and lane-control logic.
7. Evaluate the integrated architecture under controlled scenarios.
8. Publish experimental findings and technical documentation.

---

## 13. Repository Structure

```text
Highway-ADAS/
│
├── OpenCV-ADAS/
│   ├── main.py
│   ├── lane_detector.py
│   └── requirements.txt
│
├── SUMO-Simulation/
│   ├── simulation.py
│   ├── network/
│   └── scenarios/
│
├── Evaluation/
│   ├── results.csv
│   ├── video_1/
│   ├── video_2/
│   ├── video_3/
│   └── video_4/
│
├── Demonstrations/
│   ├── clear_road.png
│   └── rainy_road.png
│
├── Documentation/
│   ├── methodology.pdf
│   └── architecture.png
│
└── README.md
```

*The directory structure represents the intended repository organisation; folders will be populated as the corresponding components are completed.*

---

## 14. Project Information

| Category | Details |
|---|---|
| Project | Highway ADAS |
| Project type | Independent high-school engineering project |
| Primary domain | Computer Vision and Automotive Systems |
| Programming language | Python |
| Perception framework | OpenCV |
| Object detection | YOLOv8 |
| Object tracking | ByteTrack |
| Simulation environment | SUMO |
| Development status | Ongoing |

---

## 15. Long-Term Objective

The central motivation behind this project is to explore the potential of accessible technologies in developing affordable highway driver-assistance architectures.

Beginning with visual perception, progressing through simulation-based experimentation and eventually investigating automated decision-making, the project aims to examine the engineering challenges involved in connecting environmental understanding with vehicle behaviour.

Rather than treating a functioning detection model as the final outcome, the broader investigation focuses on the complete development process: perception, estimation, simulation, evaluation and control.

**The project is an ongoing exploration, with each development stage intended to build upon the findings and limitations of the previous one.**
