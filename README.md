Gym Environment Wrapper for MATLAB

-Bu proje Python'ın gymnasium kütüphanesinde sunulan reinforcement learning ortamlarını MATLAB'de kullanmanıza imkan vermektedir. GymEnv MATLAB sınıfının Python ortamındaki GymWrapper sınıfına bağlanmasıyla bu özellik gerçekleştirilmiştir.

-Proje Python 3.11.8 sürümünde geliştirilmiştir.Gerekli kütüphaneleri Python ortamınıza indirmek için bu komutu terminalde çalıştırabilirsiniz:
```pip install -r requirements.txt```

-Bir Gym ortamını kullanmak için MATLAB kodunuzda aşağıdaki biçimde bir MATLAB RL Environment oluşturun. Diğer MATLAB reinforcement learning fonksiyonlarını (train,sim gibi) bu env ile kullanabilirsiniz. 
```env = GymEnv("<Gym ortamının ismi>");```

Örneğin,
```
env = GymEnv('Pendulum-v1');
trainOpts = ... 
agent = ...
trainingStats = train(agent, env, trainOpts);
```

-Ortamı opsiyonel parametreleriyle oluşturmak için:

```env = GymEnv("<Gym ortamının ismi>","<parametre1>","<değer1>","<parametre2>","<değer2>", ...);```

Örneğin,

```env = GymEnv("FrozenLake-v1","is_slippery",false,"render_mode","human");```

-Grafik gösterimi için "render_mode" parametresine "human" değerini verebilirsiniz.

Not:
Kodu çalıştırmak için GymEnv.m ve gym_wrapper.py dosyalarını MATLAB path'inize eklemeniz gerekmektedir.
Python ortamının stabil çalışabilmesi için aşağıdaki kod parçasını dosyanıza ekleyebilirsiniz:
```
pyenv("Version","<Kullanmak istediğiniz python.exe dosyasının yolu>");
folderPath = pwd;
if count(py.sys.path, folderPath) == 0
    insert(py.sys.path, int32(0), folderPath);
end
clear py.gym_wrapper
```

Hazırlayan: Emre Erdoğan

- [Gymnasium](https://gymnasium.farama.org/)  
- [MATLAB Reinforcement Learning Toolbox](https://www.mathworks.com/products/reinforcement-learning.html)





