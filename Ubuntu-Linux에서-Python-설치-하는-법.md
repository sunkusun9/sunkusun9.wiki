1. Python을 빌드하기 위해 Linux를 업그레이드하고, 필드하기 위한 패키지들을 설치합니다.

```bash
sudo apt-get update
sudo apt install software-properties-common
sudo apt install build-essential
sudo apt install gdb lcov pkg-config zlib1g-dev libncurses5-dev libgdbm-dev libnss3-dev libssl-dev libreadline-dev libffi-dev libsqlite3-dev wget libbz2-dev libgdbm-compat-dev liblzma-dev libreadline6-dev tk-dev uuid-dev
```

2. Python을 다운로드 받고 압축을 풉니다.

Python3.12.6 버젼 기준

```bash
wget https://www.python.org/ftp/python/3.12.6/Python-3.12.6.tar.xz
tar -xvf Python-3.12.6.tar.xz
```

3. Python을 빌드하고 설치합니다.

```bash
cd Python-3.12.6
./configure --enable-optimizations
make -j 4
make altinstall
```
```