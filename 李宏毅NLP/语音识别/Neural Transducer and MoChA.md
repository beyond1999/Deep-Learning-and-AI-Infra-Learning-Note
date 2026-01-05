![image-20260105215109898](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105215109898.png)

![image-20260105215152140](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105215152140.png)

![image-20260105215205206](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105215205206.png)

他可以一批一批地读声音讯号，

那window开多大呢，从五到三十发现，如果没有 attention 越长错误率越高，因为相当于用最后一个acoustic feature来代表整个window

有attention 就没那么终于



LSTM

local word attention 前一个 time stamp attention的分数，那些weight 那些alpha放到下一个 输入里

![image-20260105220921391](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105220921391.png)

![image-20260105221014076](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105221014076.png)

![image-20260105221022745](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105221022745.png)

![image-20260105221153540](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105221153540.png)