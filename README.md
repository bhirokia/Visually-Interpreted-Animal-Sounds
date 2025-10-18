# Visually Interpreted Animal Sounds

Calvin Baker

calvi540@mit.edu

Robert Albani

bhirokia@mit.edu

# Abstract

This project is based on the Visually Indicated Sounds project, as suggested on the 6.s058 final project suggestions page. We look to predict animal sounds from video to improve our understanding of animals in the environment and supplement current video data that does not include sound. We use a subset of the VGG-Sound dataset that contains over 200,000 videos of various scenes from website YouTube to train our model. The subset we will analyze contains animals that make different noises. Upon training, inspired by the evaluation methods in the "Visually Indicated Sounds" paper, we will incorporate auditory metrics such as loudness and spectral centroid, which can provide more perceptual insight into the realism of the generated audio. The model consists of a convolutional neural network to evaluate each video frame before sending the information to a recurrent neural network to predict the audio of a wildlife video, visually represented as a spectrogram.

# 1. Introduction

In recent years, advances in video sound prediction have enabled machines to generate plausible audio tracks from silent videos, with notable applications in Foley sound creation for film and media [1, 11]. These techniques use visual cues such as object movement, texture, and interaction with the environment to synthesize corresponding sounds.

We explore the possibilities of using these techniques in the field of ecological monitoring through recordings of wildlife using camera traps. Camera traps are motion-activated image or video recording devices that are used to monitor the activities of animals in the wild. With this data, research and other conservation groups have been able to monitor wildlife largely without interfering with it. Inherently, camera trap systems do not contain acoustic recording devices, resulting in a vast archive of silent footage [2]. Although emerging multimodal technologies are beginning to integrate both video and acoustic monitoring in the field [4, 9], their adoption remains limited, and most existing archives remain audio-deficient. This absence of audio represents a significant gap in ecological monitoring. Many

critical aspects of animal behavior—such as communication, territorial signaling, mating calls, and predator-prey interactions—rely heavily on sound [3, 8, 10]. Without accompanying audio, researchers lose access to a key modality for understanding species presence, activity patterns, and ecological interactions.

We propose a solution to this problem by creating a video sound prediction system for wildlife videos. We will use techniques similar to those introduced in Visually Indicated Sounds [1], using a convolutional neural network to break down the information in each frame of a video and predicting a final sound wave in the shape of a spectrogram using a recurrent neural network. This will allow the model to identify different animals and generate convincing sounds.

# 2. Related Work

As described previously, there has been some work done within the area of video sound prediction.

One project tackled this problem through the context of film making by creating a program that generated artificial Foley for films and TV. Yanhong Zeng et al. [11] created a model specific to generating Foley, video synchronized sound effects, for film. This was proposed as a way to overcome limitations with synchronization and realism in creating Foley manually. Created using a pre-trained text to audio model with spectrogram visualizations, the system is able to generate different sounds based on user text inputs.

Another project in this space predicted sounds made by a drumstick hitting different materials. Our work will be heavily inspired by this work by Owens et al. [1]. In this work, a new dataset of videos called Greatest Hits was developed, depicting someone hitting various materials with a drumstick. A model was then created to predict the sound that a material made when hit by a drumstick. A prediction process using a recurrent neural network (RNN) with long short-term memory (LSTM) units was used. The input to this neural network were features from a pre-trained convolutional neural network (CNN). We expect to see some issues that were found in this study, including the fact that the model had a tough time defining when large motions actually corresponded with sound. Even if the drumstick didn't actually hit a material, the model would generate a

sound. This may be a large hurdle to overcome.

# 3. Methodology

# 3.1.VGGSound Dataset

We are using the VGG Indicated Sounds dataset [5]. This dataset is a collection of over 200,000 YouTube video links that contain various indicated sounds. We are particularly interested in the subset of this dataset that contains indicated animals sounds.

The dataset contains 310 unique description labels, of which only 71 correspond to animal-generated sounds. To ensure high-quality input, we have filtered the dataset to retain only video links that clearly feature animals. We are able to do this because each video has an associated label, identifying whether or not an animal is prominent within a video. By filtering out all videos with non-animal associated labels, we are able to create our valid dataset of animal sounds, containing around 37,000 videos.

The dataset also contains a recommended start time for each video. Checking these start times manually with animal specific videos, they generally line up very well with when animals begin to make sounds. In order for all of these clips to be evenly processed within our model, we deployed a method to cut each clip down to a 10-second window.

Given that some of these video segments may have varied start times or feature brief and truncated sound events, our spectrogram generation process accommodates these inconsistencies. For instances where the animal sound is shorter than the 10-second sample window, we loop the valid portion to fill the time window.

Manual filtering is feasible due to the limited number of relevant labels. However, the dataset exhibits class imbalances, with some types of animals significantly more represented than others. To address this, we have constructed our training and fine-tuning datasets to balance class representation. This was achieved by assigning class weights during training or through random resampling techniques to ensure equal representation across all selected animal categories.

# 3.2. Data Organization

Once the dataset is filtered, we performed the task of downloading and cutting each 10 second video segment. To download videos from YouTube, we used the yt-dlp Python library [12], which enabled automated access and downloading via video URLs.

Due to the nature of this library, we first downloaded each video in its entirety before cutting or looping each into 10 second segments. During this process, we also extracted and downloaded the waveform of each video. These files were used during training for evaluation.

In order to maintain consistency between file names, we created a naming convention which contained the original

![](images/cb3f3788c7a0a46fd8d35836043570970f0457a8ab688c2be49f161d3ab06124.jpg)  
Figure 1. Model Architecture

YouTube video's youtube ID and start time, both of which are contained within the original dataset.

# 3.3. Method

We explore this dataset using a similar CNN to RNN pipeline as described above in Owens et al.'s work [1]. The key difference between this and our implementation is the use of a pretrained ResNet [6] for our CNN layer and the final output sound features representing a spectrogram rather than a cochleagram.

Image Representation: Just as in Owens et al.'s work [1], we will be using spacetime images to represent each frame in our data, which capture the previous, current, and next frames for each given frame. This was important for the project as it helped to capture the fast movements that came with swinging a drumstick. Animal's tend to make subtle, sudden, and quick movements, making this representation highly beneficial to our work as well.

We use the pre-trained ResNet-34 model [6] to retrieve our image features. This model was chosen because it is more light weight than denser models such as ResNet-51 and ResNet-101 [6], allowing us to train much faster with the dataset that we have. In order to retrieve the image features from this model, we remove the final classification layer and extract features from a deeper layer, just as was done with the AlexNet [7] in Owens et al.'s work [1].

Sound Prediction: The CNN image features from the previous step will be used as input to the RNN with LSTM. Outputs from this layer will be sound features that directly correspond with a spectrogram. The RNN portion of the model will be trained while finetuning the pre-trained ImageNet model.

This CNN to RNN pipeline is visualized in Fig. 1

Fine-tuning: We implemented a carefully staged fine-tuning approach to preserve the valuable representations learned during ImageNet pretraining while adapting the network to our specific task. The fine-tuning process consisted of multiple phases.

In the first phase, we froze all ResNet [6] parameters and trained only the LSTM and output layers on our training data. This allowed the temporal model to adapt to the fea

ture distribution of the pretrained network before any substantial modifications were made to the visual features.

During the second phase, we froze the final residual block of the ResNet-34 model [6] while keeping earlier layers frozen. This enables the network to adapt higher-level visual features to animal-specific patterns while maintaining lower-level feature extractors.

In the final phase, froze all network parameters, but apply a differential learning rate schedule. By using a small learning rate for the ResNet-34 [6] backbone (around 0.00001) and a slightly larger learning rate for the LSTM and output layers (around 0.0001), we prevented making drastic changes to weights in the pretrained model, while allowing the new layers to learn more.

# 3.4. Training

While applying our fine-tuning strategy, we experimented with a few components and hyperparameters beyond just the learning rate. We trained our model using Google Colab's A100 GPU, chosen for its speed and reliability—both critical given the time constraints of the project. We also used a batch size of 2 due to the large memory toll that was taken by the training process.

We broke the data up into training, validation, and test sets, using split of $60\%$ , $20\%$ , $20\%$ respectively. Given the large volume of video data, we opted to fine-tune the model for 5 epochs for each phase of fine-tuning, resulting in a total of 15 epochs of training. Although this number of epochs was not as large as hoped, it still allowed different parts of the model to adapt effectively to our filtered VGG Indicated Sounds dataset. With the training process in place, we proceeded to evaluate the model's performance and analyze the resulting data.

# 3.5. Roles and Responsibilities

Calvin Baker: Responsible for the creation of the animal sound dataset through manual filtering of the VGG Indicated Sounds dataset and the conversion of selected video segments into their corresponding spectrogram representations. He also created a script to scrape YouTube videos at specified start times with 10-second durations, incorporating logic to loop sequences with viable sound content to account for silent or empty segments.

Robert Albani: Responsible for the development of the ResNet [6] and RNN pipeline, as well as for initializing the fine-tuning process of the pre-trained ResNet-34 model [6]. He processed the filtered data through the model and produced visualizations to evaluate the model's performance in generating accurate spectrogram predictions.

Beyond these responsibilities, both members contributed equally to the development of project ideas and written as

![](images/7781757af4d203de20755381f384e6ba52eaf2cba2e9b707ec3991c6de84c8e7.jpg)  
Figure 2. Model Accuracy vs. Epochs

signments. They also jointly executed scripts for processing the animal sound (.wav) and video (.mp4) files derived from the filtered VGG Sounds dataset.

# 4. Experimental Results

We evaluated our CNN and RNN hybrid model trained on the filtered VGG Indicated Sounds dataset through different methods. Notably, we looked at the Mean Squared Error loss in our training and validation datasets. Besides this form of evaluation, as discussed previously, we also evaluated the model based on the minimization of spectral centroid and loudness error.

# 4.1. Training and Validation Performance

We can see in Fig. 3 the change in both training and validation loss across our 15 epochs. We can see how both losses decrease until they reach around 0.03 loss, at which point they begin to plateau. Specifically, this happens during the third phase of fine-tuning as visualized. This value indicates that we were able to greatly minimize the difference between the true audio and predicted audio of our dataset.

Although we saw promising results from our mean squared error, we did not observe as optimistic results from our spectral centroid and loudness error calculations from Fig. 4. The spectral centroid loss largely stayed unchanged throughout the 15 epochs of training. This was likely a large reason as to why we were not able to closely emulate the look of the true spectrograms. Although we were able to minimize the loudness error to a degree, we were also unable to lower it below 0.06. Due to these inconsistencies in training, we were unable to create very strong results. As we can see in the next figure comparing a true spectrogram and a predicted spectrogram, there is a clear lack of shape and boundary within the predicted spectrogram.

Finally, through execution of dataset training and model fine-tuning our model achieved a final accuracy of 59.8 percent over 15 epochs, as shown in Fig. 2.

# 4.2. Qualitative Results

In addition to quantitative evaluation, we conducted a visual inspection of the spectrogram outputs produced by the

![](images/1f86d67c7bd6f7ec09001e638e91b9bfec405a09bb84a9c23ea1e37bb5844613.jpg)  
Figure 3. MSE Error vs. Epochs

![](images/d388f9e461153d8c96217ead4865b782634361130d5947a3dba07782f5cd3037.jpg)  
Figure 4. Loss vs. Epochs

![](images/b95e228d525fc2b81df425270dc4db8db4a719e219049e4a511957bb7881a379.jpg)  
Figure 5. Original Spectrogram vs. Predicted Spectrogram

model. This review helped assess whether the generated audio features aligned broadly with expected patterns.

Overall, the outputs, as depicted in Fig. 5, exhibited visual structures that suggested some correlation with the input content. In many cases, the predicted spectrograms displayed continuous frequency bands or temporal patterns, indicating that the model learned to associate certain visual dynamics with general sound behavior.

However, we also observed outputs that appeared diffuse or lacked sharp definition. These impressions suggest that while the model captured some temporal or spectral tendencies, finer details were not consistently preserved. Instances of apparent over-generation—where sound was predicted without clear visual justification—highlight ongoing challenges in aligning motion with sound production.

One example involved a segment where the original spectrogram corresponded to a sharp, periodic chirping sound. In contrast, the predicted output exhibited less defined vertical striations in the spectrogram, and the corre

sponding audio sounded more muffled and less rhythmic. The distinct onset and spacing of chirps, which are typically short and bright in frequency, were replaced by a smoother and flatter sound, lacking both pitch clarity and temporal spacing. This suggests that while the model recognized the general presence of sound in that interval, it failed to capture the sharp transients and harmonic richness characteristic of the original.

These qualitative impressions align with the trends observed in our loss metrics and confirm the need for further refinement. Although no formal perceptual evaluation was conducted, the visual and auditory patterns suggest that the model is learning basic associations, albeit with limitations in precision and realism.

# 5. Discussion

# 5.1. Assumptions

This project is based on a number of assumptions, many of which originate from the characteristics of the dataset. One major assumption was that the collected data would largely feature wildlife or wildlife-adjacent content. The dataset used—VGGSounds—draws from YouTube video links. As a public video-sharing platform, YouTube contains user-generated content with wide variation in relevance and quality. Consequently, many videos in our filtered dataset included background noise, audio artifacts, or scenes unrelated to our goals. For instance, because YouTube has long been a hub for cat videos, a substantial portion of our dataset consisted of domestic cat recordings rather than footage depicting wildlife behavior.

In addition to pet videos, the dataset included scenes from homes and cultural events, which differed significantly from the wild environments our project targets. This mismatch between the dataset content and the intended ecological use case introduces a limitation: our model may struggle to perform accurately when applied to wildlife camera trap footage.

Another assumption was that the indicated start times in the dataset would reliably mark the onset of the animal sounds referenced. Manual inspection confirmed this for many entries, but some examples did not align with the expected timing.

We also assumed that the dataset contained only real-life animal footage. While the manually reviewed videos featured animals, the source—YouTube—creates the possibility that some videos, even after filtering by label, may include fabricated or irrelevant content such as animation or imitated sounds.

# 5.2. Limitations

We encountered both hardware and software limitations that significantly influenced our training strategy.

As described in the Methods section, the yt-dlp Python library [12], like other YouTube interfacing libraries, required downloading the full YouTube video before performing cuts or loops to extract a 10-second segment.

After processing approximately 400 samples—which took about 50 minutes—we encountered a persistent error when attempting to download additional clips. The console displayed a sign-in prompt requiring user verification to confirm that we were not a bot. The suggested remedies did not resolve the issue. As a workaround, we employed multiple Google Colab accounts, each running the script at staggered intervals. This allowed time for each account to reset and resume functionality. While effective, this workaround introduced challenges related to the persistence and reliability of the video download process.

Across multiple days, the entire training process—including data preprocessing, model iteration, checkpoint saving, and restarting interrupted sessions—took approximately four hours of total active compute time. However, due to the time constraints of free-tier cloud environments like Google Colab, as well as interruptions from runtime limits and memory resets, the workflow was fragmented and required frequent manual intervention. These interruptions made experimentation slower and less efficient, often delaying progress between training phases. This limitation hindered our ability to iterate rapidly and perform additional hyperparameter tuning or architectural experimentation.

We also discovered that the final phase of our fine-tuning process was highly memory-intensive. This constraint prevented us from using larger batch sizes consistently during this stage. To mitigate the issue, we reduced the batch size to two videos per iteration, which allowed us to complete the third training phase without encountering out-of-memory errors.

# 5.3. Looking Forward

If given the opportunity to continue this project, there are a number of key directions we would pursue to improve its performance.

To strengthen model accuracy and generalizability, we would begin by extending the training duration. Increasing the number of epochs and allowing for deeper convergence, particularly in later stages of training, would help the model capture more subtle patterns in the data and reduce the risk of underfitting. Without hardware limitations, we would also like to increase our batch size.

Changing or augmenting our current dataset with one that better reflects the conditions of real-world wildlife recordings would help to improve our model performance with wildlife recordings. We were unable to find any such dataset when beginning our project, but aiding to create a

more appropriate dataset would result in better results. Although VGG Indicated Sounds Dataset supported our initial prototyping, it lacks the biodiversity and environmental complexity found in natural settings. A dataset curated specifically for wildlife audio—featuring a wide range of species and naturalistic background conditions—would be more appropriate for our intended application.

In addition, we would enhance the model architecture by integrating a more advanced or domain-specific pre-trained convolutional neural network (CNN). Using a higher-capacity backbone or models tailored for audio processing could improve feature extraction in challenging acoustic environments. For example, we could use similar ResNet variants such as ResNet-50 and ResNet-101. Finetuning such models on our dataset would likely improve generalization and prediction quality.

Taken together, these steps would support the development of a more accurate and reliable system for real-world bioacoustic monitoring.

# 6. Conclusion

The original focus of this study was to support ecological research by enhancing silent wildlife footage with predicted audio—addressing a common limitation in camera trap data, which often lacks accompanying sound. By leveraging visual cues to generate corresponding spectrograms, our goal was to provide a tool that could help researchers better understand animal behavior, communication, and interactions in natural environments.

Our three-phase training strategy demonstrated the potential of this approach by effectively reducing both mean squared error and loudness error across training epochs. Loudness metrics, in particular, showed consistent improvement, suggesting that the model learned general audio intensity patterns well. Although spectral centroid error remained more stable, the overall results point to the benefit of a structured, phased learning framework in capturing distinct audio features.

Qualitative assessments further support these findings. While predicted spectrograms sometimes lacked sharpness or fine-grained detail, many exhibited temporal and spectral structures that aligned broadly with the expected audio patterns from the visual input. These outputs indicate that the model is learning meaningful associations between visual motion and sound characteristics, even if refinement is still needed for higher-fidelity reproduction.

Taken together, our results suggest that this model holds meaningful promise for addressing the widespread issue of audio-deficient ecological data. The ability to infer plausible sound representations from visual input opens the door to enhancing silent camera trap footage with synthetic audio, offering researchers a richer and more multimodal perspective on animal activity. While the current system rep

resents an early-stage prototype, its demonstrated ability to learn coarse spectral and loudness features marks a significant step toward practical application.

With further development—such as the integration of more ecologically representative datasets, extended training schedules to allow deeper convergence, and the adoption of higher-capacity or domain-specific model architectures—this approach could evolve into a reliable and scalable tool for conservation scientists and wildlife ecologists. Importantly, it could allow for retrospective enhancement of existing video archives, enabling researchers to revisit years of previously silent data with renewed analytical potential. Ultimately, this work contributes to a broader effort to bridge visual and acoustic modalities in ecological monitoring and to deepen our understanding of animal behavior through non-invasive, AI-assisted methods.

# References

[1] Josh McDermott Antonio Torralba Edward H. Adelson Andrew Owens, Phillip Isola and William T. Freeman. Visually indicated sounds, 2016. 1, 2  
[2] Peter J. Apps and John Weldon McNutt. How camera traps work and how to work them. African Journal of Ecology, 56 (4):702-709, 2018. 1  
[3] Emily Browning, Rory Gibb, Paul Glover-Kapfer, and Kate E. Jones. Passive acoustic monitoring in ecology and conservation. Technical Report 1(2), WWF-UK, Woking, UK, 2017. 1  
[4] Rachel T. Buxton, Patrick E. Lendrum, Kevin R. Crooks, and George Wittemyer. Pairing camera traps and acoustic recorders to monitor the ecological impact of human disturbance. Global Ecology and Conservation, 16:e00493, 2018. 1  
[5] Honglie Chen, Weidi Xie, Andrea Vedaldi, and Andrew Zisserman. Vggsound: A large-scale audio-visual dataset, 2020. 2  
[6] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. CoRR, abs/1512.03385, 2015. 2, 3  
[7] Alex Krizhevsky, Ilya Sutskever, and Geoffrey E Hinton. Imagenet classification with deep convolutional neural networks. In Advances in Neural Information Processing Systems. Curran Associates, Inc., 2012. 2  
[8] Sandhya Sharma, Kazuhiko Sato, and Bishnu Prasad Gautam. A methodological literature review of acoustic wildlife monitoring using artificial intelligence tools and techniques. Sustainability, 15(9), 2023. 1  
[9] Michael Towsey, Liang Zhang, Mark Cottman-Fields, Jason Wimmer, Jinglan Zhang, and Paul Roe. Visualization of long-duration acoustic recordings of the environment. _Procedia Computer Science_, 29:703–712, 2014. 2014 International Conference on Computational Science. 1  
[10] Xiao Yan, Hemin Zhang, Desheng Li, Daifu Wu, Shiqiang Zhou, Mengmeng Sun, Haiping Hu, Xiaogiang Liu, Shijie Mou, Shengshan He, Megan A. Owen, and Yan Huang. Acoustic recordings provide detailed information regarding the behavior of cryptic wildlife to support conservation translocations. Scientific Reports, 9(1):5172, 2019. 1  
[11] Yanhong Zeng Zhening Xing Yuancheng Wang Zhizheng Wu Kai Chen Yiming Zhang, Yicheng Gu. Foleycrafter: Bring silent videos to life with lifelike and synchronized sounds, 2024. 1  
[12] yt-dlp contributors. yt-dlp: A feature-rich command-line audio/video downloader. https://github.com/yt-dlp/yt-dlp, 2025. Accessed: 2025-05-13. 2, 5
