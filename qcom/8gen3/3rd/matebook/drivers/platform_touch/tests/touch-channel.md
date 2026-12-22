# 维护环境的触摸帧通道

本实验不安装到常规桌面。独占采样器持有硬件和中断，消费进程只在
`/dev/touchlab0` 提供单读者的六字节事件流。两个程序都不接管
`/dev/touch0`。只在已确认没有桌面、原触屏驱动和蓝牙的独占维护环境中运行。
禁止同时启动两个采样器或消费者。不要在硬件活动时强杀采样器。

1. 以 root 运行 `touch_dma_lab_exclusive sample --exclusive`，记录输出的 PID 和
   SHMID。不能用 sudo 转发进程的 PID。
2. 在 35 秒窗口内，用另一终端以 root 启动 `touch_consumer PID SHMID`。
   等待 `attached readonly=1`。若未附着，采样器仍能独立执行，不能把这次采样
   作为通道成功的证据。
3. 用 `sudo devcmd /dev/touchlab0 status` 观察 sequence 和 received。空触帧也计数。
   真实按下、移动、抬起由 frame_queue 转成事件，只有触摸产生记录。
   收到完成标记并排空尾帧后消费者直接退出并打印摘要。仅在尚有事件待取时最多等 200 ms。
4. 比较 worker 的 published 与消费者 sequence、received。验收需要两端正常退出、
   总量均为 1000、reason=eos、complete=1、lost/invalid/stalls 为零。first_stall_seq 给出首次停顿前最后交付的序号，零表示没有停顿。mean_us 和 max_us 从写入共享槽到消费端取帧，
   不包含采集、识别及桌面显示。retries 是覆盖期间的重读次数。未打开事件读者时，
   records_read 为零，持续触摸可填满事件队列，drops 不代表共享通道丢帧。
   仅有空触帧不能证明手势交互。

## 边界和故障行为

EwokOS 的 shmat 忽略 flags，root 在内核 shm.c 的 check_access 中总有写权限。
写者以 root:root 独占创建命名 0640 段。读者先挂载测试节点，再降权至 UID 1、
保留 GID 0，按组获得 AP_RW_R。attach 要求已知 PID、UUID、段号、键、协议魔数
和一次对同页预留区的 SYS_GET_PROC 输出拒绝。拒绝校验的依据是该版本内核
get_proc 调用 user_write_ok。部署至不同内核应先复核权限语义。此处不防御
恶意 root 或同组信息读取。硬件 DMA 页和用户共享环分开，只公开识别后的接触点。
消费端对数据没有写操作，不发送 IPC 至采样器。

16 槽单写者环中，每个字以 release/acquire 发布与读取，并核验前后序号。
覆盖时跳至最新帧，先取消已交付的触点。过时、非法帧或超过 350 ms 无新帧均
触发取消。后续有效帧重新建立接触。启动等待上限 50 秒，开始后中断超过 2 秒
或所有者退出、PID 复用均结束会话。重新启动必须重新取得 PID 和段号。
最后一帧提交后写者先发布完成序号，读者按此序号排空。异常退出或无标记关闭均不算成功。正常关闭时写者清除槽内接触数据并分离，最后一个映射释放后内核
回收内存。强制终止不保证清零，内核在找不到原 owner 时会放宽访问，不能把
实验通道当作机密输入的安全边界。

主机回归在 platform_touch 下运行，覆盖 50,000 帧并发读写及异常场景。

```sh
cc -std=c11 -pthread -fsanitize=address,undefined tests/channel_test.c frame_queue.c -o aarch64/channel_test
aarch64/channel_test
```
