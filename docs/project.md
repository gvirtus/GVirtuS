# The project: history, people, institutions

*GVirtuS is older than most of the software it now runs. This chapter tells how a component for virtual machines
became a general service for remote GPUs, who wrote it, and which universities, research centres and companies took
part. Dates come from the history of the repository and from the publications, affiliations from the title pages of
the papers.*

![Timeline from 2009 to 2027: first sources, Euro-Par paper, ARM clusters, RAPID, applications, edge, unified memory, RDMA, deep learning, generated wrappers](figures/timeline.svg)

## History

### Origin: GPUs for the clouds of science (2009–2012)

The first commit is of 30 September 2009, at the University of Naples "Parthenope". The aim was to fill the gap
between clusters owned by a laboratory, which could have GPUs, and virtual clusters rented from a cloud, which could
not use them: the device belonged to the host. The answer was a *split driver* at the level of CUDA. A front-end in
the guest intercepted the calls, a back-end in the host executed them, and a communicator between the two hid the
hypervisor. The design was presented at Euro-Par 2010 by Giulio Giunta, Raffaele Montella, Giuseppe Agrillo and
Giuseppe Coviello. Front-end, communicator and back-end are still the parts of the
[architecture](architecture.md#components).

If the communicator is a network, the guest need not be on the same machine, nor be a guest at all. With Giuliano
Laccetti of the University of Naples "Federico II", and Florin Isaila and Javier Garcia Blas of the Universidad Carlos
III de Madrid, the component became a general-purpose virtualization service. A fluid simulator was among its first
users.

### Low-power devices, and a European project (2013–2018)

Remote execution is most valuable where a GPU could never be installed. From 2013 the group studied clusters of ARM
processors that share high-end GPUs, then Android devices. Between 2015 and 2017 the European project
[RAPID](https://cordis.europa.eu/project/id/644312) (Horizon 2020, grant agreement 644312) developed an acceleration
service for low-power devices, and [chose
GVirtuS](https://lists.openstack.org/pipermail/openstack/2018-March/046178.html) as the base of its component for
GPUs. The year with most commits in the history of the repository is 2017.

![Columns: commits for each year from 2009 to 2027](figures/activity.svg)

In the same period GVirtuS was used in applications: interpolation of marine bathymetry, image denoising, antivirus
protection of Android devices, and workflows for crowdsourced data of the sea.

### The edge, and modern CUDA (2019–2024)

In 2019 the sources were restructured and moved to CMake, and the work on offloading at the edge was published. In
2020 the repository moved to its present place. In 2021 contributions arrived from the Technology Innovation Institute
of Abu Dhabi, and wrappers for cuDNN opened the way to neural networks. Unified memory, in which a program reads what
a kernel wrote without any call, is among the hardest parts of CUDA to carry across a network: a first solution
appeared at CCGrid 2022. An RDMA communicator for InfiniBand followed in 2024, and its
[paper](https://doi.org/10.1007/978-3-031-85700-3_14) in 2025.

### Every library, every distance (2026–)

In 2026 a study with Aalborg University and University College Dublin showed inference with unmodified deep learning
frameworks on devices without a GPU. The project then changed its method. CUDA had grown to about 18 000 exported
functions, too many to follow by hand, and the wrappers are now [generated](architecture.md#generated-wrappers) from
the headers of the installed toolkit. On this base rest the features of this documentation: all the CUDA libraries,
coherent shared memory, parallel and packed copies, encryption, and the [GPUs of several
machines](deployment.md#gpus-of-several-machines) as devices of one program.

## People

### Authors of the original design

Giulio Giunta, Raffaele Montella, Giuseppe Agrillo and Giuseppe Coviello, in the
[paper of 2010](https://doi.org/10.1007/978-3-642-15277-1_37). Giuseppe Coviello wrote the first implementation.

### Contributors to the code

In alphabetical order, from [`contributors.txt`](../contributors.txt):

| | | |
| --- | --- | --- |
| Mariano Aponte | Giuseppe Coviello | Roberto Di Lauro |
| Carmine Ferraro | Flora Giannone | Sokol Kosta |
| Antonio Mentone | Raffaele Montella | Carlo Palmieri |
| Valentina Pelliccia | Antonio Pilato | Juan Pablo Ruiz |
| Vincenzo Santopietro | | |

### Co-authors of the publications

Giuseppe Agrillo, Luigi Ambrosio, Theodoros Aslanidis, Dimitris Chatzopoulos, Ciro Giuseppe De Vita, Dimitris
Deyannis, Diana Di Luccio, Carles Fernández, Ian Foster, Nikhil B. Gaikwad, Ardelio Galletti, Javier Garcia Blas,
Giulio Giunta, Darshan Kadiluvagilu Thimme Gowda, Cheol-Ho Hong, Sotiris Ioannidis, Florin Isaila, Giuliano Laccetti,
Luca Landolfi, Marco Lapegna, Lara López, F. Lucarelli, Xiaoyu Luo, Livia Marcellino, Iakovos Mavroidis, Gennaro
Mellone, Francisco Javier Nieto, Dimitrios S. Nikolopoulos, David Oro, Giuseppe Salvi, Ivor Spence, Rafail Tsirbas,
Giorgos Vasiliadis, Terpsichori-Helen Velivassaki, Javier Vera and Wenrui Yu, with several of the contributors above.

If your name is missing or wrong, please open an issue.

## Institutions

The list contains the affiliations of the authors of the papers below, as printed there, and of the contributors to
the code. It records a participation in research, and does not imply an endorsement.

| Institution | Country | Participation |
| --- | --- | --- |
| **University of Naples "Parthenope"**, Department of Science and Technologies | Italy | origin and coordination, since 2009 |
| University of Naples "Federico II", Department of Mathematics and Applications | Italy | virtualization service, ARM clusters, unified memory |
| Aalborg University Copenhagen | Denmark | mobile and edge offloading, unified memory, deep learning |
| Universidad Carlos III de Madrid | Spain | virtualization service for HPC |
| Queen's University Belfast | United Kingdom | ARM and x86 remoting; RAPID |
| Sapienza University of Rome | Italy | Android devices; RAPID |
| University of Chicago, Computation Institute | United States | offloading, environmental applications |
| Argonne National Laboratory | United States | environmental workflows |
| Foundation for Research and Technology – Hellas (FORTH) | Greece | antivirus offloading; coordination of RAPID |
| University College Dublin | Ireland | deep learning on devices without a GPU |
| Technology Innovation Institute, Abu Dhabi | United Arab Emirates | contributions to the code, 2021 |
| Herta Security, Atos Spain, SingularLogic | Spain, Spain, Greece | industrial partners of RAPID |

**Funding.** The papers of 2016 and 2017 acknowledge the European Commission, grant agreement 644312 (RAPID). That on
ARM and x86 machines also acknowledges the Engineering and Physical Sciences Research Council of the United Kingdom.

## Publications

The [first](https://doi.org/10.1007/978-3-642-15277-1_37) and the [most
recent](https://doi.org/10.1109/icc59461.2026.11587741) describe the idea and its present use; cite the one closer to
your work.

### The system

* Yu, W., Aslanidis, T., Gowda, D. K. T., Luo, X., Chatzopoulos, D., Montella, R., & Kosta, S. (2026, May).
  [Virtualized GPU Offloading for AI Inference: Enabling Deep Learning Frameworks on GPU-less
  Devices](https://doi.org/10.1109/icc59461.2026.11587741). In ICC 2026 - IEEE International Conference on
  Communications (pp. 1-6). IEEE.
* Aponte, M., Mellone, G., De Vita, C. G., Salvi, G., Gaikwad, N. B., & Kosta, S. (2025). [Boosting GPGPU
  Virtualization and Multiplexing with RDMA Communication](https://doi.org/10.1007/978-3-031-85700-3_14). In Parallel
  Processing and Applied Mathematics (pp. 193-206). Lecture Notes in Computer Science. Springer, Cham.
* Montella, R., Di Luccio, D., De Vita, C. G., Mellone, G., Lapegna, M., Laccetti, G., Kosta, S., & Giunta, G. (2022,
  May). [Enabling the CUDA Unified Memory model in Edge, Cloud and HPC offloaded GPU
  kernels](https://doi.org/10.1109/ccgrid54584.2022.00099). In 2022 22nd IEEE International Symposium on Cluster,
  Cloud and Internet Computing (CCGrid) (pp. 834-841). IEEE.
* Mentone, A., Di Luccio, D., Landolfi, L., Kosta, S., & Montella, R. (2019, October). [CUDA virtualization and
  remoting for GPGPU based acceleration offloading at the
  edge](https://link.springer.com/chapter/10.1007/978-3-030-34914-1_39). In International Conference on Internet and
  Distributed Computing Systems (pp. 414-423). Springer, Cham.
* Montella, R., Giunta, G., Laccetti, G., Lapegna, M., Palmieri, C., Ferraro, C., ... & Nikolopoulos, D. S. (2017).
  [On the virtualization of CUDA based GPU remoting on ARM and X86 machines in the GVirtuS
  framework](https://link.springer.com/article/10.1007/s10766-016-0462-1). International Journal of Parallel
  Programming, 45(5), 1142-1163.
* Montella, R., Kosta, S., Oro, D., Vera, J., Fernández, C., Palmieri, C., ... & Laccetti, G. (2017). [Accelerating
  Linux and Android applications on low-power devices through remote GPGPU
  offloading](https://doi.org/10.1002/cpe.4286). Concurrency and Computation: Practice and Experience, 29(24), e4286.
* Montella, R., Ferraro, C., Kosta, S., Pelliccia, V., & Giunta, G. (2016, December). [Enabling android-based devices
  to high-end gpgpus](https://link.springer.com/chapter/10.1007%2F978-3-319-49583-5_9). In International Conference on
  Algorithms and Architectures for Parallel Processing (pp. 118-125). Springer, Cham.
* Montella, R., Giunta, G., & Laccetti, G. (2014). [Virtualizing high-end GPGPUs on ARM clusters for the next
  generation of high performance cloud
  computing](https://link.springer.com/content/pdf/10.1007/s10586-013-0341-0.pdf). Cluster computing, 17(1), 139-152.
* Laccetti, G., Montella, R., Palmieri, C., & Pelliccia, V. (2013, September). [The high performance internet of
  things: using GVirtuS to share high-end GPUs with ARM based cluster computing
  nodes](https://link.springer.com/chapter/10.1007/978-3-642-55224-3_69). In International Conference on Parallel
  Processing and Applied Mathematics (pp. 734-744). Springer, Berlin, Heidelberg.
* Montella, R., Coviello, G., Giunta, G., Laccetti, G., Isaila, F., & Blas, J. G. (2011, September). [A
  general-purpose virtualization service for HPC on cloud computing: an application to
  GPUs](https://link.springer.com/chapter/10.1007/978-3-642-31464-3_75). In International Conference on Parallel
  Processing and Applied Mathematics (pp. 740-749). Springer, Berlin, Heidelberg.
* Giunta, G., Montella, R., Agrillo, G., Coviello, G. (2010) [A GPGPU Transparent Virtualization Component for High
  Performance Computing Clouds](https://link.springer.com/chapter/10.1007/978-3-642-15277-1_37). In: Euro-Par 2010 -
  Parallel Processing. Euro-Par 2010. Lecture Notes in Computer Science, vol 6271. Springer, Berlin, Heidelberg

### Applications in the literature

* Montella, R., Di Luccio, D., Marcellino, L., Galletti, A., Kosta, S., Giunta, G., & Foster, I. (2019).
  [Workflow-based automatic processing for internet of floating things crowdsourced
  data](https://doi.org/10.1016/j.future.2018.11.025). Future Generation Computer Systems, 94, 103-119.
* Montella, R., Marcellino, L., Galletti, A., Di Luccio, D., Kosta, S., Laccetti, G., & Giunta, G. (2018). [Marine
  bathymetry processing through GPGPU virtualization in high performance cloud
  computing](https://doi.org/10.1002/cpe.4895). Concurrency and Computation: Practice and Experience, 30(24), e4895.
* Deyannis, D., Tsirbas, R., Vasiliadis, G., Montella, R., Kosta, S., & Ioannidis, S. (2018, June). [Enabling
  gpu-assisted antivirus protection on android devices through edge
  offloading](https://doi.org/10.1145/3213344.3213347). In Proceedings of the 1st International Workshop on Edge
  Systems, Analytics and Networking (pp. 13-18).
* Marcellino, L., Montella, R., Kosta, S., Galletti, A., Di Luccio, D., Santopietro, V., ... & Laccetti, G. (2017,
  September). Using GPGPU accelerated interpolation algorithms for marine bathymetry processing with on-premises and
  cloud based computational resources. In International Conference on Parallel Processing and Applied Mathematics (pp.
  14-24). Springer, Cham.
* Galletti, A., Marcellino, L., Montella, R., Santopietro, V., & Kosta, S. (2017). [A virtualized software based on
  the NVIDIA cuFFT library for image denoising: performance analysis](https://doi.org/10.1016/j.procs.2017.08.310).
  Procedia computer science, 113, 496-501.
* Di Lauro, R., Lucarelli, F., & Montella, R. (2012, July). SIaaS-sensing instrument as a service using cloud
  computing to turn physical instrument into ubiquitous service. In 2012 IEEE 10th International Symposium on Parallel
  and Distributed Processing with Applications (pp. 861-862). IEEE.
* Di Lauro, R., Giannone, F., Ambrosio, L., & Montella, R. (2012, July). [Virtualizing general purpose GPUs for high
  performance cloud computing: an application to a fluid simulator](https://doi.org/10.1109/ispa.2012.136). In 2012
  IEEE 10th International Symposium on Parallel and Distributed Processing with Applications (pp. 863-864). IEEE.

## Licence

GVirtuS is free software under the [Apache License 2.0](../LICENSE).
