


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



----


Worked for 29s

### SSD FTL 관점에서 DDR5 대비 LPDDR5 사용 시 예상되는 문제점 분석

### 0\. Executive Summary

작은 크기의 Metadata를 빈번하게 Random Read/Update하는 SSD FTL(Flash Translation Layer) 관점에서 LPDDR5를 채택할 때 가장 우려되는 것은 Peak Bandwidth의 부족이 아니라, DRAM 접근 증폭(Access Amplification)과 이에 따른 내부 자원 경합 및 Tail Latency 증가입니다.

특히 DDR5 Side-band ECC에서 LPDDR5 Inline ECC로 전환하는 경우, DRAM뿐만 아니라 SSD Controller의 Memory Subsystem 전체를 재검토할 필요가 있습니다.

| 핵심 문제                    | 발생 원인                     | SSD에 미치는 영향              | 검토 우선순위 |
| ------------------------ | ------------------------- | ------------------------ | ------- |
| Read Amplification       | ECC 별도 접근, Burst 단위 접근    | Random Read IOPS 감소      | 매우 높음   |
| Write Amplification      | Partial Write, ECC RMW    | Random Write 성능 감소       | 매우 높음   |
| Read/Write 간섭            | Data와 ECC의 Bus 공유         | Mixed Workload 성능 감소     | 매우 높음   |
| Tail Latency 증가          | ECC Cache Miss, Queue 경합  | P99.9/P99.99 악화          | 매우 높음   |
| DRAM 용량 감소               | ECC 저장 영역 확보              | Mapping Cache Miss 증가 가능 | 높음      |
| Memory Controller 복잡도 증가 | ECC Cache, RMW, Hazard 관리 | ASIC 면적 및 검증 비용 증가       | 높음      |
| Bank/Row 경합              | 추가 ECC 접근 및 주소 매핑         | Random Access 효율 저하      | 높음      |
| 전력 효율 저하 가능성             | 추가 DRAM Command 및 데이터 이동  | IOPS/W 개선 효과 상쇄          | 중상      |
| 저전력 상태 복귀 지연             | Clock 및 Power State 전환    | Idle 이후 응답 지연 증가         | 중간      |
| Power Loss Protection 부담 | Dirty ECC 및 Metadata 처리   | 전원 차단 복구 설계 복잡화          | 높음      |

다만 LPDDR5가 모든 면에서 불리한 것은 아닙니다. 독립적인 x16 Channel 구성, 작은 Burst 전송 단위, 높은 Pin당 전송속도 등은 오히려 작은 Metadata 접근에 유리할 수 있습니다.

따라서 아래에서는 다음 두 가지 영향을 구분하겠습니다.

* DRAM Architecture 차이: DDR5 vs. LPDDR5

* ECC Architecture 차이: Side-band ECC vs. Inline ECC

공개된 AMD Memory Controller 및 Altera의 설계 문서에서도 Inline ECC 사용 시 Partial Write, Random Access, Mixed Read/Write에 의한 성능 저하 가능성을 명시하고 있습니다. 2026-10-28 +2

### 1\. SSD FTL의 Metadata Workload 특성

FTL은 Host의 논리 주소를 NAND Flash의 물리 주소로 변환하고, NAND의 상태와 데이터 배치를 관리하는 SSD 내부 핵심 계층입니다.

### 1.1. 주요 Metadata 종류

아래 크기는 전형적인 설계를 이해하기 위한 예시이며, 실제 SSD 제품별 구현에 따라 달라집니다.

| Metadata              | Entry 크기 예시 | Read 빈도 | Update 빈도 | 접근 특성             |
| --------------------- | ----------- | ------- | --------- | ----------------- |
| L2P Mapping Table     | 4~8 B       | 매우 높음   | 높음        | Random            |
| P2L Mapping Table     | 4~8 B       | 중간      | 높음        | Random/Sequential |
| Page Validity Bitmap  | 1 bit       | 높음      | 매우 높음     | Bit-level Update  |
| Valid Page Count      | 2~4 B       | 높음      | 높음        | Counter Update    |
| Block State Table     | 4~32 B      | 높음      | 높음        | Random            |
| Wear Leveling Table   | 2~8 B       | 중간      | 중간        | Random            |
| Free Block List       | 4~8 B       | 높음      | 높음        | Pointer Update    |
| NAND Management Table | 수 B~수십 B    | 중간      | 중간        | Random            |
| NVMe Command Context  | 수십~수백 B     | 매우 높음   | 매우 높음     | Random            |

* L2P: Logical-to-Physical Address Mapping

* P2L: Physical-to-Logical Address Mapping

특히 L2P Mapping Table, Page Validity Bitmap, Valid Page Count는 작은 단위의 Read/Update가 빈번하게 발생하므로 Inline ECC의 영향을 우선적으로 검토해야 합니다.

### 1.2. Host I/O 한 건이 발생시키는 내부 Metadata 접근

### 4 KiB Random Write 처리 예시

Read 중심

Update 중심

개념적인 Metadata 접근 관계입니다. 실제 접근 순서와 NAND Program 완료 시점은 FTL의 일관성 및 영속성 정책에 따라 달라집니다.

Host에서 4 KiB Write Command 한 건이 들어오더라도 SSD 내부에서는 여러 건의 작은 Metadata 접근이 발생할 수 있습니다.

더 중요한 점은 이러한 접근이 항상 독립적이지는 않다는 것입니다. 앞선 Metadata Read 결과가 다음 동작을 결정하는 \*\*Dependency Chain(의존성 사슬)\*\*을 형성하기도 합니다.

이는 DRAM의 높은 Peak Bandwidth만으로 해결하기 어려운 문제입니다.

### 2\. 근본적인 문제: Metadata Entry와 DRAM Access Granularity의 불일치

FTL에서 사용하는 Metadata Entry 크기는 보통 수 Byte 수준이지만 DRAM은 Burst 단위로 데이터를 전송합니다.

예를 들어 Burst Length 16(BL16)을 사용하는 다음 두 가지 구성을 비교해 보겠습니다.

| 항목                      | DDR5  | LPDDR5 |
| ----------------------- | ----- | ------ |
| Data Bus Width          | x32   | x16    |
| Burst Length            | 16    | 16     |
| Data Burst Size         | 64 B  | 32 B   |
| L2P Entry Size          | 8 B   | 8 B    |
| Entry 1개당 접근 데이터        | 64 B  | 32 B   |
| Data Read Amplification | 8배    | 4배     |
| 유효 데이터 전송 효율            | 12.5% | 25%    |

이는 특정 Bus Width와 Burst Length를 가정한 비교입니다. DDR5 x16이나 Burst Chop을 적용하면 결과가 달라질 수 있습니다. PG456 +2

### 8 B Metadata Read 시 실제 Data 전송량

DDR5 x32, BL16 — 64 B

8B

8B

8B

8B

8B

8B

8B

8B

LPDDR5 x16, BL16 — 32 B

8B

8B

8B

8B

요청 데이터

추가 전송 데이터

여기까지만 보면 LPDDR5가 오히려 FTL Metadata 접근에 유리할 수 있습니다.

하지만 Inline ECC를 적용하면 상황이 달라집니다.

### 3\. 문제 ①: Metadata Read Amplification

### 3.1. Side-band ECC vs. Inline ECC

8 B L2P Mapping Entry를 읽는 경우를 가정하겠습니다.

### DDR5 Side-band ECC

### LPDDR5 Inline ECC — ECC Cache Miss

DDR5 x32+8과 LPDDR5 x16, BL16을 가정한 예시입니다. Inline ECC 배치 및 ECC Codeword 크기는 Memory Controller 구현에 따라 달라집니다.

이 경우 DDR5는 Data와 ECC를 동시에 가져올 수 있지만, LPDDR5는 ECC Cache에 필요한 ECC 정보가 없다면 추가 Read를 수행해야 합니다.

| 항목                            | DDR5 Side-band | LPDDR5 Inline (Hit) | LPDDR5 Inline (Miss) |
| ----------------------------- | -------------- | ------------------- | -------------------- |
| 요청 크기                         | 8 B            | 8 B                 | 8 B                  |
| Data 전송량                      | 64 B           | 32 B                | 32 B                 |
| 공유 Data Bus상의 ECC 전송량         | 0 B            | 0 B                 | 32 B                 |
| 공유 Data Bus 총 전송량             | 64 B           | 32 B                | 64 B                 |
| DRAM Read Burst 수             | 1              | 1                   | 2                    |
| Data Bus Access Amplification | 8배             | 4배                  | 8배                   |

여기서 DDR5의 ECC 전용 Bus 전송량은 별도로 존재합니다.

중요한 것은 전송 Byte 수가 동일하더라도 DRAM Command 수와 Bank 접근 횟수가 다를 수 있다는 점입니다.

### 3.2. ECC Cache Hit Ratio가 핵심 변수

ECC Cache가 Read에도 활용되는 구현이라고 가정하면, 예상 Read Burst 수는 다음과 같습니다.

N_{\\text{RD}}=1+(1-H_{\\text{ECC}})=2-H_{\\text{ECC}}

여기서 는 ECC Cache Hit Ratio입니다.

| ECC Cache Hit Ratio | 평균 Read Burst 수 | 추가 Burst Overhead |
| ------------------- | --------------- | ----------------- |
| 100%                | 1.00            | 0%                |
| 90%                 | 1.10            | 10%               |
| 75%                 | 1.25            | 25%               |
| 50%                 | 1.50            | 50%               |
| 25%                 | 1.75            | 75%               |
| 0%                  | 2.00            | 100%              |

FTL의 L2P Mapping Table은 SSD 용량에 비례하여 매우 커질 수 있고, Uniform Random I/O에서는 지역성(Locality)이 낮아질 수 있습니다.

따라서 ECC Cache의 크기가 충분하지 않으면 다음과 같은 문제가 발생합니다.

* ECC Cache Thrashing

* 추가 ECC Read 증가

* DRAM Command Queue 점유율 증가

* Bank Conflict 증가

* FTL Core의 Metadata 응답 대기 증가

AMD DDRMC5는 Inline ECC의 Write RMW Overhead를 줄이기 위해 32-entry ECC Cache를 제공하는 실제 사례입니다. 다만 모든 Controller의 ECC Cache가 Read Cache 역할도 수행하는 것은 아니므로 해당 기능은 별도로 확인해야 합니다. PG456

### 4\. 문제 ②: Small Metadata Update에 따른 RMW Amplification

SSD FTL 관점에서는 Read보다 Small Random Update가 더 까다로운 문제가 될 가능성이 높습니다.

### 4.1. 두 가지 종류의 RMW

RMW는 Read-Modify-Write의 약어입니다.

LPDDR5 Inline ECC에서는 두 종류의 RMW가 발생할 수 있습니다.

| 종류            | 발생 이유                                            |
| ------------- | ------------------------------------------------ |
| Data RMW      | ECC Codeword보다 작은 Data를 변경하기 위해 기존 Data를 읽어야 함   |
| ECC Block RMW | 여러 ECC Code를 저장한 ECC Block에서 일부 ECC Code만 변경해야 함 |

### Data RMW

예를 들어 32 B Data에 대해 하나의 ECC Codeword를 생성하는 구조에서 8 B만 Update한다면, 변경되지 않는 나머지 24 B까지 알아야 새로운 ECC를 생성할 수 있습니다.

### ECC Block RMW

여러 Data Block의 ECC Code가 하나의 ECC Burst 영역에 모여 있다면, 하나의 ECC Code를 변경하기 위해 기존 ECC Block을 읽고 수정해야 할 수 있습니다.

### LPDDR5 Inline ECC의 8 B Random Update

Data RMW와 ECC Block RMW가 모두 발생하고 Cache 및 Data Mask 최적화가 없는 예시입니다. 128 B는 이 예시의 값이며 모든 구현에 적용되는 최대치는 아닙니다.

### 4.2. 8 B Metadata Update 비교

DDR5 Side-band ECC도 Partial Write 시 Data RMW가 발생할 수 있다는 점을 반드시 고려해야 합니다.

| 동작                      | DDR5 Side-band ECC | LPDDR5 Inline ECC |
| ----------------------- | ------------------ | ----------------- |
| Old Data Read           | 64 B               | 32 B              |
| Old ECC Read            | 병렬 처리              | 32 B              |
| New Data Write          | 64 B               | 32 B              |
| New ECC Write           | 병렬 처리              | 32 B              |
| Data Bus Traffic        | 128 B              | 128 B             |
| DRAM Read/Write Burst 수 | 2                  | 4                 |
| Access Amplification    | 16배                | 16배               |

가정: 두 방식 모두 Data RMW가 필요하고, LPDDR5는 ECC Block RMW도 필요한 경우입니다.

총 Byte 수가 동일하더라도 LPDDR5는 두 배의 Read/Write Burst가 필요할 수 있습니다.

따라서 LPDDR5의 성능 저하는 단순한 Bandwidth 관점보다 Command Processing Capacity 및 접근 의존성 관점에서 분석해야 합니다.

실제로 AMD는 Partial Write가 Inline ECC 대역폭 손실을 심화한다고 설명하고, Altera는 Data Mask 활성화, Command Reordering 및 Random Mixed Traffic 감소를 권장합니다. 2026-10-28 +1

### 4.3. FTL Metadata 종류별 위험도

| Metadata             | 주된 Update 형태        | RMW 위험도  |
| -------------------- | ------------------- | -------- |
| L2P Mapping Entry    | 4~8 B 교체            | 높음       |
| Page Validity Bitmap | 1 bit 변경            | 매우 높음    |
| Valid Page Count     | Increment/Decrement | 매우 높음    |
| Wear Counter         | Counter 증가          | 높음       |
| Block State          | 일부 Bit Field 변경     | 높음       |
| Linked List Pointer  | 4~8 B 변경            | 높음       |
| Metadata Journal     | Sequential Append   | 상대적으로 낮음 |

특히 Bitmap 및 Counter의 경우 FTL 알고리즘 자체가 기존 값을 읽고 수정하는 동작을 포함하므로, Memory Controller의 ECC RMW까지 중복되는 상황을 방지하는 것이 중요합니다.

### 5\. 문제 ③: DRAM 내부 Resource Bottleneck

LPDDR5 Inline ECC에 의한 추가 접근은 SSD Controller에서 여러 종류의 자원을 동시에 소모합니다.

### SSD Memory Subsystem의 병목 발생 위치

주황색은 Inline ECC 및 Small Random Access에 의해 추가적인 병목이 발생할 수 있는 자원입니다. 실제 내부 Pipeline 순서를 나타내지는 않습니다.

| Resource          | LPDDR5 Inline ECC 사용 시 예상 문제     | 주요 측정 지표               |
| ----------------- | -------------------------------- | ---------------------- |
| Request Queue     | 요청당 내부 Transaction 증가            | Queue Occupancy        |
| Outstanding Table | Transaction 완료까지 점유 시간 증가        | Outstanding Full Cycle |
| ECC Cache         | Random Metadata 접근에 의한 Thrashing | Hit/Miss Ratio         |
| ECC Engine        | Check 및 Encode 처리량 부족            | Busy Cycle             |
| RMW Buffer        | Partial Write 누적                 | Buffer Full Cycle      |
| Hazard Tracking   | 동일 Codeword 접근 직렬화               | Stall Cycle            |
| Command Scheduler | Data/ECC Command 경합              | Command Issue Rate     |
| CA Bus            | ACT/PRE/RD/WR 증가                 | CA Bus Utilization     |
| DQ Bus            | Data와 ECC 전송 경합                  | Data/ECC Traffic Ratio |
| DRAM Bank         | Row Conflict, Bank Hotspot       | Row Hit Ratio          |
| Refresh Resource  | Refresh 중 서비스 지연                 | Refresh Stall Cycle    |

CA는 Command/Address, DQ는 Data Input/Output을 의미합니다.

### 5.1. Bank 및 Row Conflict

DDR5 Side-band ECC에서는 Data와 ECC가 같은 Command에 의해 접근되는 병렬 구조를 구성할 수 있습니다.

반면 Inline ECC에서는 Data와 ECC의 주소 매핑에 따라 다음 문제가 발생할 수 있습니다.

| Data/ECC 배치     | 예상 문제                          |
| --------------- | ------------------------------ |
| 동일 Bank, 동일 Row | 상대적으로 낮은 Row 전환 비용             |
| 동일 Bank, 다른 Row | PRECHARGE 및 ACTIVATE 추가 발생 가능  |
| 다른 Bank         | 병렬 접근 가능, Bank 자원 추가 소모        |
| 다른 Channel      | 접근 병렬성 향상, Channel 간 부하 불균형 가능 |
| 특정 Bank에 ECC 집중 | ECC Bank Hotspot 발생 가능         |

따라서 LPDDR5 Memory Controller의 Address Mapping Policy를 설계할 때 Data의 Bank Interleaving만 고려해서는 부족합니다.

ECC Address Mapping과 Data Address Mapping을 함께 최적화해야 합니다.

DDR5와 LPDDR5의 Bank 수와 Bank Group 구성 역시 제품 및 동작 모드에 따라 다릅니다. AMD의 구현 예에서는 DDR5 x4/x8 소자는 32 Banks, LPDDR5 및 DDR5 x16 소자는 16 Banks 구성을 사용합니다. 반면 LPDDR5를 2개의 독립적인 x16 Channel로 구성하면 추가적인 병렬성을 확보할 수 있습니다. PG456 +2

### 6\. 문제 ④: Read/Write Interference 및 Tail Latency

이 부분은 Enterprise SSD의 QoS(Quality of Service) 관점에서 특히 중요합니다.

### 6.1. Host Read와 내부 Metadata Write의 간섭

Host에서는 Random Read만 요청하고 있더라도 SSD 내부에서는 다음 동작에 의해 Metadata Write가 발생할 수 있습니다.

* GC(Garbage Collection)

* Wear Leveling

* Background Data Migration

* Mapping Cache 관리

* Read Disturb 관리

* Metadata Checkpoint

결과적으로 Host Read:Write 비율이 100:0이라도 내부 DRAM Workload는 반드시 Read-only가 되지는 않습니다.

### 공유 DRAM에서 Read/Write 간섭 발생 예시

Read

Write/RMW

ECC Access

ECC Cache Miss 및 RMW가 발생하는 개념적 예시입니다. 실제 DRAM Timing Diagram은 아닙니다.

LPDDR5 Inline ECC에서는 Write 관련 추가 Read와 Write가 DRAM Scheduler에 삽입됩니다.

이에 따라 다음 현상이 발생할 수 있습니다.

* Read-to-Write / Write-to-Read Turnaround 증가

* Write Drain 구간 증가

* Head-of-Line Blocking

* Read Request Starvation

* Background GC에 의한 Foreground Read 지연

### 6.2. Queue Utilization과 Latency의 비선형 관계

DRAM의 추가 접근에 의한 서비스 시간이 증가하면 Queue Utilization도 증가합니다.

단순화한 M/M/1 Queueing Model에서는 평균 응답시간이 다음과 같습니다.

T=\\frac{S}{1-\\rho}

* : 평균 서비스 시간

* : Resource Utilization

| Resource Utilization | 평균 응답시간    |
| -------------------- | ---------- |
| 50%                  | 서비스 시간의 2배 |
| 70%                  | 3.33배      |
| 80%                  | 5배         |
| 90%                  | 10배        |
| 95%                  | 20배        |

예를 들어 기존 DDR5 시스템의 병목 자원 Utilization이 70%인 상태에서 Inline ECC 등에 의해 동일 자원의 서비스 요구량이 30% 증가한다면 Utilization은 91%가 됩니다.

이 경우 성능이 단순히 30% 나빠지는 것이 아니라 Queueing Latency가 급격히 증가할 수 있습니다.

실제 SSD DRAM Controller는 Multi-bank, Multi-channel, Priority Scheduling 등을 사용하는 복잡한 시스템이므로 이 모델로 실제 P99.9 Latency를 직접 예측할 수는 없습니다. 다만 병목 자원의 포화에 따른 비선형적인 Latency 증가를 이해하는 데 유용합니다.

### 7\. 정량적 분석: FTL Metadata Access Simulator

아래는 FTL의 Metadata Read/Update 빈도에 따라 DDR5와 LPDDR5의 DRAM 접근량을 비교하는 간단한 분석 모델입니다.

### 모델 가정

| Parameter       | DDR5        | LPDDR5                      |
| --------------- | ----------- | --------------------------- |
| Data Bus Width  | x32         | x16                         |
| Burst Size      | 64 B        | 32 B                        |
| Metadata Read   | 1 Burst     | 1~2 Bursts                  |
| Metadata Update | 2 Bursts    | 2~4 Bursts                  |
| Data RMW        | 항상 발생한다고 가정 | 항상 발생한다고 가정                 |
| ECC RMW         | 병렬 처리       | Cache 및 Data Mask에 따라 감소 가능 |

### FTL Metadata Workload Calculator

모든 수치는 가정에 기반하며 실제 SSD 측정값이 아닙니다.

Host Read IOPS

### 3,200 KIOPS

Host Write IOPS

### 100 KIOPS

Host Read당 DRAM Metadata Read

1회

Host Write당 DRAM Metadata Read

2회

Host Write당 DRAM Metadata Update

4회

LPDDR5 ECC Read Cache Hit Ratio

25%

ECC Update 시 추가 Read 발생률

75%

Update당 ECC Write Burst 발생률

100%

Metadata Reads/s

### 3.40 M

Metadata Updates/s

### 0.40 M

DRAM Burst Processing Load

DDR5 Side-band ECC

4.20 M/s

LPDDR5 Inline ECC

7.45 M/s

DDR5 대비 LPDDR5 Burst 수 변화

### 77.4%

Data Bus Traffic

DDR5

0.269 GB/s

LPDDR5

0.238 GB/s

DDR5의 별도 ECC Bus 트래픽은 제외했습니다. ECC Write 발생률은 Coalescing 및 Cache Write-back 이후 장기 평균을 의미합니다. ACT/PRE, Refresh, GC 및 User Data Traffic은 포함하지 않았습니다.기본 가정으로 초기화

이 분석에서 중요한 것은 다음과 같습니다.

LPDDR5는 DDR5보다 Data Bus Traffic이 더 적으면서도 DRAM Burst 처리량 요구사항은 더 높을 수 있습니다.

즉, DRAM Bandwidth Utilization이 10~20%에 불과하더라도 Command Scheduler, Bank, RMW Buffer 등이 병목이 되어 SSD IOPS가 제한될 수 있습니다.

이 때문에 FTL용 DRAM의 경쟁력을 GB/s만으로 비교하는 것은 충분하지 않습니다.

### 8\. 문제 ⑤: DRAM Capacity 감소와 NAND 접근 증가 가능성

Inline ECC가 전체 DRAM 용량의 일부를 사용한다는 점도 대용량 Enterprise SSD에서 중요합니다.

User Data 64 B마다 ECC 8 B를 저장하는 구조라면 전체 물리적 DRAM 용량 중 약 11.11%가 ECC에 할당됩니다.

C_{\\text{usable}}=C_{\\text{physical}}\\times\\frac{8}{9}

### 8.1. DRAM Capacity 비교

| Data용 물리적 DRAM 용량 | DDR5 Side-band ECC 가용 용량 | LPDDR5 Inline ECC 가용 용량 | 차이       |
| ----------------- | ------------------------ | ----------------------- | -------- |
| 4 GiB             | 4 GiB                    | 3.56 GiB                | 0.44 GiB |
| 8 GiB             | 8 GiB                    | 7.11 GiB                | 0.89 GiB |
| 16 GiB            | 16 GiB                   | 14.22 GiB               | 1.78 GiB |
| 32 GiB            | 32 GiB                   | 28.44 GiB               | 3.56 GiB |
| 64 GiB            | 64 GiB                   | 56.89 GiB               | 7.11 GiB |

DDR5 Side-band ECC는 ECC용 DRAM 용량을 별도로 확보한 경우입니다. AMD의 공개된 Inline ECC 구현도 이러한 용량 비율을 사용합니다. PG456

### 8.2. 64 TB SSD의 L2P Mapping Table 사례

가령 64 TB SSD에서 4 KiB 단위의 Page-level Mapping을 사용한다면 다음과 같습니다.

N_{\\text{entry}}=\\frac{64\\times10^{12}}{4096}

| L2P Entry Size | 전체 L2P Table 용량 |
| -------------- | --------------- |
| 4 B            | 62.5 GB         |
| 6 B            | 93.75 GB        |
| 8 B            | 125 GB          |

이는 압축하지 않은 직접 매핑을 가정한 이론적인 용량입니다.

Inline ECC로 인해 Mapping Cache에 할당할 수 있는 DRAM 용량이 감소하고, 그 결과 Mapping Cache Miss가 증가한다면 다음과 같은 연쇄 문제가 발생할 수 있습니다.

Inline ECC 저장 영역 증가

FTL Mapping Cache Capacity 감소

Mapping Cache Miss 증가 가능

NAND Metadata Page Read 증가

User Data Read와 NAND Resource 경합

Host IOPS 감소 및 Tail Latency 증가

이 경우 수십 ns 수준의 DRAM 접근 차이보다 추가적인 NAND Mapping Page Read가 SSD Latency에 훨씬 큰 영향을 미칠 수 있습니다.

물론 동일한 유효 DRAM Capacity를 확보하거나 Mapping Table을 효율적으로 압축한다면 이 문제는 완화할 수 있습니다.

### 9\. 문제 ⑥: SSD Power Efficiency

LPDDR의 가장 큰 채택 이유 중 하나는 낮은 전력 소비입니다. 그러나 FTL Metadata Workload에서는 LPDDR 자체의 소비 전력뿐만 아니라 Metadata Operation 한 건을 완료하는 데 필요한 에너지를 비교해야 합니다.

E_{\\text{metadata}} =
N_{\\text{ACT}}E_{\\text{ACT}}
+N_{\\text{PRE}}E_{\\text{PRE}}
+N_{\\text{RD}}E_{\\text{RD}}
+N_{\\text{WR}}E_{\\text{WR}}
+E_{\\text{MC}}

Inline ECC는 다음과 같은 양면성을 가집니다.

| Power 관점               | 기대 효과              |
| ---------------------- | ------------------ |
| 낮은 DRAM I/O 전압         | 전력 절감 가능           |
| ECC 전용 PHY 제거          | 전력 절감 가능           |
| 작은 Data Burst          | 전송 에너지 감소 가능       |
| 추가 ECC Read/Write      | 에너지 소비 증가          |
| 추가 ACT/PRE             | DRAM Core 에너지 증가   |
| RMW Buffer 및 ECC Cache | SRAM 및 Logic 전력 증가 |
| Queue Stall 증가         | 동일 작업 완료 시간 증가 가능  |
| Low-power State 활용     | Idle Power 감소 가능   |

### 9.1. Power Efficiency 상쇄 효과

### LPDDR 전력 절감 효과 상쇄 분석

LPDDR의 접근당 에너지 (DDR 대비)

60%

DRAM 접근 횟수 (DDR 대비)

1.50배

DDR5 대비 LPDDR5의 Operation당 동적 에너지

### 90.0%

DDR5

100.0%

LPDDR5

90.0%

손익분기점: LPDDR의 접근 횟수가 DDR 대비 1.67배보다 많아지면 이 단순 모델에서는 동적 에너지 절감 효과가 사라집니다.

모든 접근의 평균 에너지 비용을 단순화한 모델이며, 실제 DRAM Power, Idle Power 및 SSD 전체 Power를 예측하는 모델은 아닙니다.

따라서 SSD 설계 시에는 다음 지표를 함께 평가하는 것이 적절합니다.

| Metric                      | 의미                            |
| --------------------------- | ----------------------------- |
| DRAM Power (W)              | DRAM 소비 전력                    |
| Memory Subsystem Power (W)  | DRAM + PHY + Controller 소비 전력 |
| pJ/Metadata Read            | Metadata Lookup 에너지           |
| pJ/Metadata Update          | Metadata Update 에너지           |
| Host IOPS/W                 | SSD Random I/O 전력 효율          |
| GB/s/W                      | SSD Throughput 전력 효율          |
| IOPS/W under QoS Constraint | Latency 요구사항을 충족하는 전력 효율      |

특히 Enterprise SSD에서는 마지막 지표가 중요합니다. 평균 소비 전력을 줄였더라도 동일 QoS를 유지하지 못하면 제품 관점에서 전력 경쟁력이 높아졌다고 보기 어렵습니다.

### 10\. 문제 ⑦: ASIC Complexity 및 Metadata Consistency

Inline ECC를 효율적으로 구현하기 위해서는 SSD Controller에 여러 추가 기능이 필요할 수 있습니다.

| 기능                      | 역할                    | 구현상 부담                      |
| ----------------------- | --------------------- | --------------------------- |
| ECC Cache               | ECC 추가 접근 감소          | SRAM 면적 및 Cache 관리          |
| RMW Buffer              | Partial Write 처리      | Buffer Capacity             |
| Write Combining         | 여러 작은 Write 병합        | Ordering 및 Flush 관리         |
| Hazard Detection        | 동일 Codeword의 접근 충돌 방지 | Comparator 및 Tracking Logic |
| ECC Address Translation | Data 주소를 ECC 주소로 변환   | Address Mapping Logic       |
| ECC-Aware Scheduling    | Data/ECC 접근 최적화       | Scheduler 복잡도               |
| ECC Cache Flush         | Dirty ECC의 일관성 유지     | Flush Protocol              |
| Error Injection         | 오류 검증                 | Verification Complexity     |

### 10.1. Metadata False Sharing

예를 들어 서로 다른 두 FTL Core가 다른 L2P Entry를 수정하더라도 해당 Entry가 동일한 ECC Codeword에 포함될 수 있습니다.

32 B ECC Codeword를 가정한 개념도입니다.

이 경우 두 Update는 논리적으로 독립적이지만 ECC 관점에서는 충돌할 수 있습니다.

이를 제대로 처리하지 못하면 Lost Update나 Data/ECC 불일치가 발생할 수 있습니다. 직렬화로 해결하면 병렬성이 떨어질 수 있습니다.

이 문제는 Side-band ECC에서도 Codeword 공유 시 발생할 수 있지만, Inline ECC에서는 별도 ECC 저장 Block까지 공유할 수 있어 추가적인 Hazard 관리가 필요할 수 있습니다.

### 10.2. Power Loss Protection

PLP(Power Loss Protection)가 있는 Enterprise SSD에서는 갑작스러운 전원 차단 시 Metadata와 User Data를 NAND에 안전하게 저장해야 합니다.

Inline ECC Cache 또는 RMW Buffer가 Dirty State를 유지하는 구조라면 다음 사항을 검증해야 합니다.

* Pending RMW 완료 또는 안전한 취소

* Data와 ECC의 일관성 유지

* Dirty ECC Cache의 처리 순서

* FTL Metadata Journal 및 Checkpoint의 정합성

* PLP Hold-up Time 내 필요한 Flush 완료

Inline ECC 때문에 PLP 시간이 반드시 증가하는 것은 아닙니다. Memory Controller의 Flush 정책과 SSD의 Metadata 영속성 설계에 따라 달라지는 사항입니다.

### 11\. 문제 해결을 위한 권장 기술

LPDDR5 기반 SSD Controller를 설계한다면 다음 기술들을 우선적으로 검토하겠습니다.

| 우선순위 | 기술                             | 해결 대상                    | 기대 효과       |
| ---- | ------------------------------ | ------------------------ | ----------- |
| 1    | On-chip Metadata Cache         | Small Random Read/Update | 매우 높음       |
| 2    | ECC Cache                      | 추가 ECC 접근                | 매우 높음       |
| 3    | Write Combining / Coalescing   | Partial Write, RMW       | 매우 높음       |
| 4    | Metadata-aware QoS Scheduling  | Read/Write 간섭            | 매우 높음       |
| 5    | Independent Multi-channel      | Bank 및 Channel 경합        | 높음          |
| 6    | Data/ECC-aware Address Mapping | Row Conflict             | 높음          |
| 7    | Metadata Layout Optimization   | Burst 낭비, False Sharing  | 높음          |
| 8    | Data Mask Optimization         | 불필요한 ECC Block RMW       | 높음          |
| 9    | Mapping Table Compression      | DRAM Capacity 손실         | 높음          |
| 10   | ECC Granularity Co-design      | RMW Amplification        | 높음          |
| 11   | Metadata Prefetch              | DRAM Read Latency        | Workload 의존 |
| 12   | Adaptive Power Management      | Wake-up Latency 및 Power  | 중상          |

### 11.1. 가장 중요한 기술: Metadata Write Combining

### 8 B Metadata Update 4건의 병합 효과

최적화 전 — 개별적으로 DRAM Update

Update 1

Data R

ECC R

Data W

ECC W

Update 2

Data R

ECC R

Data W

ECC W

Update 3

Data R

ECC R

Data W

ECC W

Update 4

Data R

ECC R

Data W

ECC W

총 Burst 수16회

최적화 후 — SRAM에서 32 B로 병합

8 B

8 B

8 B

8 B

32 B Data W

32 B ECC W

총 Burst 수2회

### 87.5% 감소

4개의 Update가 동일 Codeword 전체를 채우고, ECC Block의 나머지 부분을 Cache 또는 Data Mask로 보존할 수 있는 이상적인 예시입니다.

이처럼 작은 Random Write를 DRAM에 직접 반영하는 대신, On-chip SRAM에서 집약한 후 Full Codeword Write로 변환하면 Inline ECC의 단점을 크게 줄일 수 있습니다.

다만 Uniform Random Workload에서는 Write Combining 기회가 부족할 수 있으므로 충분한 Buffer Size, 적절한 Eviction Policy 및 PLP 설계가 필요합니다.

### 11.2. 권장 SSD Memory Subsystem Architecture

Small Metadata Access에 최적화하기 위한 권장 논리 구조입니다. 구체적인 모듈 배치와 Pipeline은 ASIC 설계에 따라 달라질 수 있습니다.

설계 철학은 DRAM에 접근한 후 Inline ECC의 Overhead를 줄이는 것뿐만 아니라, 애초에 작은 Random Metadata 접근이 DRAM에 도달하는 빈도를 줄이는 것입니다.

### 12\. DDR5 vs. LPDDR5 비교를 위한 검증 방법론

실제 SSD Controller를 개발한다고 가정하면, 다음과 같이 단계별로 검증하는 것을 권장합니다.

### 12.1. ECC 영향과 DRAM Architecture 영향의 분리

가능하다면 다음 네 가지 Configuration을 비교해야 합니다.

| Configuration | DRAM   | ECC 방식    | 검증 목적                        |
| ------------- | ------ | --------- | ---------------------------- |
| A             | DDR5   | Disabled  | DDR5 Architecture Baseline   |
| B             | DDR5   | Side-band | Side-band ECC 비용             |
| C             | LPDDR5 | Disabled  | LPDDR5 Architecture Baseline |
| D             | LPDDR5 | Inline    | Inline ECC 비용                |
| E (선택)        | DDR5   | Inline    | ECC 방식의 독립적인 영향 확인           |

ECC Disabled 구성은 신뢰성 평가가 아니라 성능 병목 분리를 위한 실험용입니다.

이렇게 해야 LPDDR5로 변경했을 때 발생한 문제의 원인이 DRAM 자체인지, Inline ECC인지, Memory Controller 구현인지 판단할 수 있습니다.

### 12.2. Design of Experiments (DoE)

DoE는 Design of Experiments(실험계획법)의 약어입니다.

| 실험 변수                 | 권장 조건                                         |
| --------------------- | --------------------------------------------- |
| Metadata Request Size | 1, 2, 4, 8, 16, 32, 64, 128 B                 |
| Read:Write Ratio      | 100:0, 99:1, 95:5, 90:10, 70:30, 50:50, 0:100 |
| Address Distribution  | Sequential, Uniform Random, Zipfian, Hot/Cold |
| Metadata Working Set  | Cache 용량 대비 0.5×, 1×, 2×, 10×, 100×           |
| Outstanding Requests  | 1, 2, 4, 8, 16, 32, 64, 128                   |
| ECC Cache Size        | Disabled, 32, 64, 128, 256, 512 entries       |
| Data Alignment        | Aligned, Misaligned                           |
| Update Granularity    | Bit, Byte, Entry, Full Codeword               |
| Channel Configuration | 1×16, 2×16, 1×32, 2×32                        |
| GC Activity           | Disabled, Low, Medium, High                   |
| DRAM Power State      | Always Active, Adaptive, Aggressive           |
| DRAM Temperature      | 제품별 지원 범위 내 저온/상온/고온                          |

특히 Uniform Random + 4~8 B Partial Update + Mixed Read/Write + High GC Activity 조합을 Stress Workload로 설정하는 것이 좋습니다.

반대로 순차 접근과 Full Codeword Write를 이상적인 대조군으로 사용해야 합니다.

### 12.3. 필수 Performance Counter 및 Telemetry

### Performance Counter 설계 체크리스트

0/24

FTL Workload Characterization

Metadata Read/Write Request Count 및 Size Histogram

L2P Cache Hit/Miss Ratio

SRAM Metadata Cache Hit/Miss Ratio

Metadata별 Access Latency Histogram

ECC 및 RMW

ECC Cache Hit/Miss/Eviction Count

Data RMW Count

ECC Block RMW Count

ECC Read/Write Bytes

ECC Hazard Stall Cycles

Write Combining Ratio

DRAM Resource Utilization

RD/WR/ACT/PRE Command Count

Per-bank Row Hit/Miss/Conflict Count

Command Queue Occupancy Histogram

RMW Buffer Full Cycles

Read/Write Turnaround Stall Cycles

DQ Bus 및 CA Bus Utilization

Refresh Stall Cycles

SSD System-Level Metrics

Host Read/Write IOPS

P50/P99/P99.9/P99.99 Latency

FTL Core Stall Cycles

NAND Channel Idle due to Metadata Dependency

GC-induced Read Latency

DRAM 및 SSD Power Consumption

PLP Flush Completion Time

 체크리스트 복사

이 중에서도 NAND Channel Idle due to Metadata Dependency를 측정하는 것이 특히 중요합니다.

NAND Channel 자체의 자원이 충분한데 FTL의 주소 변환 또는 Metadata 처리 완료를 기다리느라 NAND Channel이 Idle 상태가 된다면, SSD의 근본적인 Performance Bottleneck이 NAND가 아닌 DRAM Subsystem이라는 의미이기 때문입니다.

### 13\. 종합 비교

아래는 최적화되지 않은 Inline ECC Controller와 일반적인 DDR5 Side-band ECC Controller를 비교한 정성적인 위험 평가입니다. 실측 점수는 아닙니다.

### FTL 관점의 상대적 설계 위험도

DDR5 Side-band

LPDDR5 Inline

Small Random Read

2/5

4/5

Partial Metadata Write

3/5

5/5

Read/Write Interference

3/5

5/5

Tail Latency 관리

2/5

5/5

DRAM Capacity 손실

1/5

4/5

ASIC Logic 복잡도

2/5

4/5

Power / PHY 비용

4/5

2/5

Package / PCB 비용

5/5

2/5

PLP 및 Consistency 검증

2/5

4/5

1 = 상대적으로 낮은 설계 부담, 5 = 높은 설계 부담. 실제 제품 사양과 Controller 최적화 수준에 따라 달라지는 공학적 평가입니다.

### 14\. 결론 및 기술 개발 방향

Enterprise SSD의 DRAM을 DDR5에서 LPDDR5로 변경할 경우, 단순한 DRAM PHY 교체 관점이 아니라 FTL과 Memory Subsystem의 Co-design(공동 최적화) 과제로 접근해야 한다고 판단합니다.

가장 우선적으로 확보할 기술은 다음 다섯 가지입니다.

| 순위  | 핵심 기술                            | 목표                              |
| --- | -------------------------------- | ------------------------------- |
| 1   | Metadata Access Reduction        | DRAM 접근 자체를 최소화                 |
| 2   | RMW-free 또는 RMW-minimized Update | 작은 Random Update의 처리 비용 최소화     |
| 3   | ECC-aware Memory Scheduling      | ECC에 의한 Resource 경합 최소화         |
| 4   | Read/Write QoS Isolation         | Mixed Workload의 Tail Latency 보장 |
| 5   | Fine-grained Resource Telemetry  | 병목 위치와 원인을 정량적으로 식별             |

특히 SSD Controller의 경쟁력 지표를 기존 DRAM Bandwidth 중심에서 다음과 같이 확장할 필요가 있습니다.

\\boxed{\\text{Metadata Operations/sec}}\\boxed{\\text{Metadata Operations/Joule}}\\boxed{\\text{P99.9 Metadata Access Latency}}

이 세 가지 지표를 Host IOPS, SSD Power 및 Host QoS와 연결하여 관리하는 것이 LPDDR 기반 Enterprise SSD의 핵심 설계 경쟁력이 될 수 있다고 생각합니다.

결국 중요한 것은 얼마나 빠른 DRAM을 사용하는가가 아니라, FTL이 얼마나 적은 DRAM 자원을 사용하면서 Metadata를 빠르고 안정적으로 처리하는가입니다.

### References

| No. | 출처 및 원문                                                 | 주요 참고 내용                               |
| --- | ------------------------------------------------------- | -------------------------------------- |
| 1   | AMD, Integrated DDR5/LPDDR5/5X Memory Controller – ECC  | Side-band/Inline ECC 구조                |
| 2   | AMD, Memory Controller Feature Summary                  | ECC Cache, RMW, Bank Architecture      |
| 3   | AMD, Performance and Capacity Summary                   | Inline ECC 용량 및 Bandwidth Overhead     |
| 4   | AMD, Short Transactions: Read vs. Write                 | Small Transaction 효율 및 Write Combining |
| 5   | Altera, HPS EMIF Efficiency When In-line ECC is Enabled | Random Mixed Traffic, RMW 및 개선 방법      |
| 6   | AMD, DRAM Addressing                                    | Bank, Row 및 Address Mapping            |
| 7   | Micron, DDR5 SDRAM                                      | DDR5 Architecture 및 Burst Length       |

분석의 한계: 본 분석은 공개 Memory Controller 기술 문서와 컴퓨터 아키텍처에 기반한 공학적 분석입니다. 특정 Enterprise SSD의 FTL Source Code, ASIC RTL, DRAM Timing Parameter 및 실측 Trace를 사용하지 않았습니다. 따라서 정량적인 IOPS 감소율이나 P99.9 Latency 증가율을 확정하려면 실제 Metadata Workload Trace 기반의 Cycle-level DRAM 및 Memory Controller Simulation이 추가로 필요합니다.



