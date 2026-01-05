![image-20260105135627621](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105135627621.png)

LAS没办法一边听一边输出

![image-20260105135849069](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105135849069.png)

![image-20260105140621816](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105140621816.png)

![image-20260105140932305](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105140932305.png) 



# CTC在训练的时候遇到的问题： 训练的每一个timestap对应的信息不能明确的被label





![image-20260105145344501](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105145344501.png)

![image-20260105145604580](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105145604580.png)





train 一个LAS 一个encoder的部分同时接出来做CTC 有两个loss 两个loss 一起train 

LAS和CTC可以放到一个model里一起trainLAS的encoder就是CTC

这句话怎么理解



![image-20260105183320270](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105183320270.png)

![image-20260105184416626](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105184416626.png)

![image-20260105213606133](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105213606133.png)



RNN-T 在 训练的时候要穷举所有的 alignment，比如 你好棒 五个，那就null null 你好棒, null  你null好棒 ... 这样穷举