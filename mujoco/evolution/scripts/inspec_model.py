import mujoco, sys
model = "D:\wahab stuff\wahab code\Evolution-1\mujoco\evolution\models\berkerly model.xml"
print('joints:', model.xml, 'actuators:', model.nu, 'keyframes:', model.nkey)
print('timestep:', model.opt.timestep)
for i in range(model.nu):
    print(i, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i))
print('home qpos:', model.key_qpos[0])
print('home ctrl:', model.key_ctrl[0])