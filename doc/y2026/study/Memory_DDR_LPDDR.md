### LPDDR5는 왜 Inline ECC를 사용하고, DDR5는 Side-band ECC를 사용하는가?

핵심 이유는 DRAM 자체의 오류 발생 특성 차이가 아니라, Memory Interface의 구조와 설계 철학의 차이입니다.

* LPDDR5: 저전력, 적은 I/O pin 수, 작은 패키지 면적, 높은 집적도가 중요하므로 기존 데이터 채널을 공유하는 Inline ECC 방식이 유리합니다.

* DDR5: 서버 및 고성능 컴퓨팅 환경에서 대역폭, 응답 지연, 데이터 신뢰성이 중요하므로 ECC 전용 채널을 사용하는 Side-band ECC 방식이 유리합니다.

다만, 정확히 말하면 DDR5도 Inline ECC를 지원할 수 있습니다. Inline ECC는 기본적으로 DRAM 소자 자체의 기능이라기보다 Memory Controller의 구현 기능이기 때문입니다.

실제로 AMD의 DDRMC5 Memory Controller는 DDR5에 대해 Inline ECC와 Side-band ECC를 모두 지원하며, LPDDR5/5X에 대해서는 Inline ECC를 지원합니다. PG456 +2

### 1\. ECC 방식별 구조 비교

ECC는 \*\*Error Correction Code(오류 정정 코드)\*\*의 약어입니다.

### DDR5 — Side-band ECC

DDR5 ECC DIMM의 40-bit subchannel 구성 예시 (32-bit Data + 8-bit ECC)

### LPDDR5 — Inline ECC

User Data

ECC Code

| 비교 항목           | DDR5 Side-band ECC       | LPDDR5 Inline ECC  |
| --------------- | ------------------------ | ------------------ |
| ECC 연산 주체       | Memory Controller        | Memory Controller  |
| ECC 저장 위치       | 별도 DRAM 소자               | 기존 DRAM 내 별도 주소 영역 |
| ECC 전용 I/O pin  | 필요                       | 불필요                |
| ECC 전용 DRAM     | 일반적으로 필요                 | 불필요                |
| Data/ECC 전송     | 병렬 전송                    | 동일 Bus 공유          |
| 추가 DRAM Command | 원칙적으로 불필요                | 필요할 수 있음           |
| 유효 데이터 대역폭 손실   | 거의 없음                    | 발생                 |
| 사용자 가용 용량 손실    | 별도 ECC DRAM으로 보완         | 발생                 |
| 추가 패키지 및 PCB 비용 | 높음                       | 상대적으로 낮음           |
| 주요 설계 목표        | Performance, Reliability | Power, Area, Cost  |

### 2\. LPDDR5에서 Side-band ECC가 비효율적인 이유

### 2.1. DRAM의 Channel Width 및 Pin Granularity

이것이 가장 근본적인 이유입니다.

DDR5는 x4, x8 등의 DRAM 소자를 조합하여 메모리 채널을 구성할 수 있지만, 일반적인 LPDDR5는 x16 단위의 채널을 사용합니다.

따라서 ECC를 위한 소량의 bit만 추가하고 싶어도 LPDDR5에서는 별도의 x16 채널을 할당해야 하는 비효율이 발생할 수 있습니다. Synopsys IP

### ECC 전용 DQ(Data I/O) 추가 비용 비교

DDR5 ECC subchannel

x8

x8

x8

x8

x8

32-bit Data + 8-bit ECC

+25% DQ

LPDDR5에 Side-band ECC를 적용하는 가상 구성

x16 Data

ECC

Unused

16-bit Data + 추가 16-bit Channel

+100% DQ

LPDDR5 Inline ECC

x16 (Data + ECC 공유)

기존 물리적 인터페이스 유지

+0% DQ

즉, LPDDR5에서 ECC 전용 채널을 구성하면 ECC bit 자체에 필요한 비용보다 훨씬 많은 하드웨어 비용이 발생할 수 있습니다. 위 수치는 DQ pin만을 비교한 예시이며, 전체 인터페이스 pin 증가율은 아닙니다.

### 2.2. SoC의 설계 비용 증가

Side-band ECC를 LPDDR5에 적용하면 다음과 같은 비용이 수반됩니다.

| Resource         | 증가하는 비용                |
| ---------------- | ---------------------- |
| SoC Die          | 추가 Memory PHY 면적       |
| SoC Package      | 추가 Bump 및 Ball         |
| DRAM Package     | 추가 I/O 및 DRAM 자원       |
| PCB              | 추가 Routing 및 배선 면적     |
| Power            | 추가 I/O Switching Power |
| Signal Integrity | 추가 고속 신호 검증 부담         |

특히 모바일 SoC(System on Chip), Automotive SoC, Embedded Controller 등에서는 이러한 비용이 중요합니다.

반면 Inline ECC는 기존 Memory PHY(Physical Layer)를 그대로 사용하면서 Memory Controller의 로직을 변경하는 것으로 구현할 수 있습니다.

### 3\. Inline ECC의 성능상 단점

Inline ECC는 하드웨어 비용을 줄이는 대신 Capacity, Bandwidth, Latency를 희생하는 구조입니다.

### 3.1. Memory Capacity 감소

가령 64-byte User Data마다 8-byte ECC Code를 저장한다고 가정하겠습니다.

\\text{Usable Capacity} =
\\text{Physical Capacity}\\times\\frac{64}{72}

### Inline ECC 자원 손실 계산기

가정: User Data 64B당 ECC 8B

물리적 용량 (GB)

Peak BW (GB/s)

사용자 가용 용량

### 14.22 GB

ECC 점유 용량

### 1.78 GB

Data 88.89%

ECC 11.11%

이상적인 유효 데이터 대역폭

### 88.89 GB/s

ECC 전송이 완전히 집약되고 추가 Command 및 RMW overhead가 없다고 가정한 값

실제로 AMD의 Inline ECC 구현에서도 전체 메모리를 보호하는 경우 물리적 용량의 약 11.11%가 ECC 저장에 사용됩니다. PG456

### 3.2. Memory Access Latency 증가

### Side-band ECC Read

### Inline ECC Read — ECC Cache Miss

개념적 타이밍 비교입니다. 실제 시간 비율이나 Command Scheduling 순서를 나타내지는 않습니다.

Inline ECC에서는 Data와 ECC Code의 물리적 주소가 다르므로 Memory Controller가 추가 접근을 수행해야 할 수 있습니다.

### 3.3. Random Write 시 RMW Overhead

RMW(Read-Modify-Write)는 기존 데이터를 읽고 일부 내용을 변경하여 다시 기록하는 동작입니다.

여러 Data Block의 ECC Code를 하나의 DRAM Burst 영역에 집약하여 저장하는 경우, 일부 ECC Code만 변경하기 위해 RMW가 필요할 수 있습니다.

이 문제를 줄이기 위해 Memory Controller에서는 ECC Cache, Write Combining, Command Reordering, Data Mask 등의 기술을 사용합니다.

실제로 AMD DDRMC5에는 32-entry Inline ECC Cache가 구현되어 있으며, Altera 역시 Inline ECC의 성능 저하를 완화하기 위해 순차 접근과 Command Reordering 등을 권장합니다. PG456 +1

### 4\. Inline ECC, Side-band ECC, On-die ECC, Link ECC 비교

중요한 것은 이 네 가지 ECC가 동일한 계층의 기술이 아니라는 점입니다.

ECC 방식별 논리적 보호 범위. 모든 오류 유형을 완전히 보호한다는 의미는 아닙니다.

| 항목                 | Inline ECC | Side-band ECC | On-die ECC | Link ECC          |
| ------------------ | ---------- | ------------- | ---------- | ----------------- |
| DRAM Cell 오류 보호    | O          | O             | O          | X                 |
| 외부 Data 전송 오류 보호   | O          | O             | X          | O                 |
| Controller에서 오류 인지 | O          | O             | 일반적으로 X    | 구현에 따름            |
| ECC 전용 DQ 필요       | X          | O             | X          | X                 |
| 사용자 용량 감소          | O          | 별도 소자로 보완     | 일반적으로 X    | X                 |
| 구현 위치              | Controller | Controller    | DRAM 내부    | Controller 및 DRAM |
| 대표 적용              | LPDDR5     | DDR5 ECC DIMM | DDR5       | LPDDR5            |

DDR5의 On-die ECC는 DRAM 내부 Cell Array의 오류를 보호하지만, Memory Controller와 DRAM 사이의 데이터 전송 오류까지 보호하지는 않습니다.

따라서 DDR5에 On-die ECC가 있다고 해서 일반 DDR5 DIMM이 서버용 ECC DIMM과 동일한 신뢰성을 갖는 것은 아닙니다.

LPDDR5의 Link ECC 역시 Inline ECC를 대체하는 기술이 아니라 상호 보완하는 기술입니다. Synopsys IP

### 5\. SSD Controller 관점에서의 시사점

Enterprise NVMe SSD의 내부 DRAM으로 DDR5와 LPDDR5를 비교한다면 다음과 같은 관점이 중요합니다.

| 설계 관점                  | DDR5 Side-band ECC | LPDDR5 Inline ECC |
| ---------------------- | ------------------ | ----------------- |
| SSD Controller ASIC 면적 | 불리                 | 유리                |
| Controller Package 비용  | 불리                 | 유리                |
| PCB 면적                 | 불리                 | 유리                |
| DRAM 유효 대역폭            | 유리                 | 불리                |
| FTL Random Access      | 유리                 | 추가 접근 부담          |
| Tail Latency 관리        | 상대적으로 유리           | ECC Cache Miss 영향 |
| Memory Capacity 효율     | 유리                 | 불리                |
| 저전력·고집적 설계             | 상대적으로 불리           | 유리                |
| Memory Controller 복잡도  | 상대적으로 낮음           | 상대적으로 높음          |

특히 SSD 내부에서는 다음과 같은 데이터가 DRAM에 저장되므로 ECC 방식에 따른 성능 영향을 검토할 필요가 있습니다.

* FTL(Flash Translation Layer) Mapping Table

* User Data Buffer

* NAND Management Metadata

* Garbage Collection 관련 Metadata

* NVMe Command Processing Context

FTL Mapping Table과 같이 작은 단위의 Random Read/Write가 빈번한 Workload에서는 Inline ECC에 따른 추가 DRAM Access가 SSD의 IOPS뿐만 아니라 99.9th Percentile Latency에도 영향을 미칠 가능성이 있습니다.

이는 구조에 기반한 공학적 추론이며, 실제 영향은 SSD Controller의 ECC Cache 크기, Cache Hit Ratio, DRAM Scheduler 및 Workload에 따라 달라집니다.

### 6\. 최종 정리

|        | Side-band ECC       | Inline ECC                   |
| ------ | ------------------- | ---------------------------- |
| 설계 철학  | 공간적 병렬화             | 시간적 다중화                      |
| 추가 비용  | Pin, PHY, DRAM, PCB | Bandwidth, Capacity, Latency |
| 최적화 대상 | Performance         | Hardware Cost & Area         |
| 대표 적용  | Server DDR5         | Mobile·Embedded LPDDR5       |

결국 컴퓨터 아키텍처 관점에서 보면 전형적인 Space-Time Trade-off입니다.

* DDR5 Side-band ECC: 하드웨어 자원을 추가하여 성능 손실을 최소화합니다.

* LPDDR5 Inline ECC: 하드웨어 자원을 공유하면서 일정 수준의 성능 손실을 감수합니다.

다만 Inline ECC가 반드시 전력 측면에서도 유리한 것은 아닙니다. 추가 DRAM 접근에 따른 에너지 소비가 발생하기 때문에 실제 Power Efficiency는 Workload와 Controller 구현을 함께 고려해야 합니다.

또한 Inline ECC는 LPDDR5의 필수 내장 기능이 아니며 DDR5에서 금지된 기능도 아닙니다. Memory Controller와 시스템 설계자가 선택하는 시스템 수준의 ECC 구현 방식이라는 것이 가장 정확한 설명입니다.

### References

| 출처           | 자료                                              |
| ------------ | ----------------------------------------------- |
| [1] Synopsys | Error Correction Code (ECC) in DDR Memories     |
| [2] AMD      | PG456 – DDR5/LPDDR5 Memory Controller ECC       |
| [3] AMD      | PG456 – Memory Controller Feature Summary       |
| [4] AMD      | PG456 – Performance and Capacity Summary        |
| [5] Altera   | HPS EMIF Efficiency When In-line ECC is Enabled |

특히 Reference \[1\]은 질문하신 LPDDR의 Channel Width 제약과 Inline ECC의 채택 이유를 직접적으로 설명하고 있어 우선적으로 읽어보시기를 권합니다.
