# DynaMimicGen-style graph behavior cloning on Square D1

The low-dimensional Square D1 row in DynaMimicGen Table 7 reports 88.67% for BC-RNN using MimicGen trajectories and 94.00% using DynaMimicGen-generated trajectories. This pilot starts with the MimicGen dataset whose 1,000 demonstrations are already available. It uses the public low-dimensional configuration and the paper's description of action conversion as references. The task-specific assets for exact reproduction are available from the authors on request. [DynaMimicGen paper](https://arxiv.org/html/2511.16223v1#A5) · [Pinned public configuration](https://github.com/automation-robotics-machines/DynaMimicGen/blob/3be112b205386307ef48fde05ce7f3b5513c7804/dmg/configs/bc_configs/low_dim/bc_rnn.json)

## Action labels and inputs

The nominal achieved-pose target uses the end-effector position and orientation recorded at the next frame, plus the demonstrated gripper command at the current frame. Use world-frame position and axis-angle rotation. The recorded Panda hand frame is rotated by −90° about its local z axis to obtain the OSC grip-site frame. The conversion agreed with the reconstructed grip-site rotations at all 152,400 archived frames, with a maximum elementwise difference of 3.0e−8. Fit a per-coordinate min–max transform on the training demonstrations and train the GMM on values in `[-1, 1]`. During simulation, invert the transform and send the resulting pose to OSC in absolute mode. All observations come from the current step and its causal recurrent history. Exclude the final frame of each trajectory, which lacks a recorded successor.

The earlier direct graph actor reconstructed the target passed to the original OSC controller by adding the scaled action to the observed current pose. Across all 151,400 usable transitions in the D1 archive, that commanded position is an average of 2.97 cm from the position recorded at the following frame. The median is 2.69 cm. The two targets represent distinct quantities in the demonstration.

The initial diagnostic rollout revealed the hand/grip-site difference. The initial absolute-action results used the unconverted hand orientation and were set aside. Their logs and checkpoints were retained. The matched pilot was restarted with the verified transform in all absolute-action arms.

After the correction, both absolute action variants successfully replayed the three checked training demonstrations (IDs 0, 125 and 250). Command targets tracked the recorded end-effector trajectory with 0.064 cm mean error, and achieved-pose targets with 2.67 cm. These open-loop replays use the recorded actions and the demonstrations' initial states. The policy pilot measures closed-loop success on new resets.

Each arm observes the same 26 original low-dimensional values, including end-effector pose, finger positions, nut features, and peg center. They are concatenated directly for BC-RNN. The graph encoder packs the same values into three labeled nodes (gripper, nut, peg) and sends two rounds of spatial messages with relative position features. It projects back to a 26-element vector, keeping the same two-layer LSTM and GMM for the temporal graph comparison. The single-frame graph arm uses a feed-forward action head with the same five-component mixture output. [Implementation](../robot_dynamics/dynamimic_square.py)

## Pilot comparisons

| Arm | Observation encoder | Action labels |
| --- | --- | --- |
| Delta BC-RNN | Flat, two-layer LSTM | Logged delta commands |
| Absolute BC-RNN | Flat, same LSTM | Achieved absolute pose |
| Absolute BC-GNN | Spatial graph | Achieved absolute pose |
| Absolute BC-Temporal GNN | Spatial graph, same LSTM | Achieved absolute pose |
| Command-target BC-RNN | Flat, same LSTM | Reconstructed absolute OSC target |
| Command-target BC-Temporal GNN | Spatial graph, same LSTM | The same absolute OSC target |

The first run uses seed 101. The full comparison repeats all six arms from scratch with seeds 102–105 for a total of 30 trained policies. Each run uses Adam at 0.001, batch size 100, 10-step training windows and recurrent blocks, and 30,000 updates. It uses the native robomimic mixture-of-Gaussians outputs and samples actions one step at a time. It evaluates with up to 600 control steps per rollout at 20 Hz. The upstream generic configuration trains for 200,000 updates with learning rate decay and evaluates 50 rollouts per candidate checkpoint. Our comparison uses a fixed smaller budget to check portability and measure the encoder swap on the same data.

The 2,000-update checkpoint is evaluated on 12 diagnostic scenes. It plays no part in checkpoint selection. Choose from steps 10,000, 20,000, and 30,000 on 30 separate validation scenes. Then evaluate the selected checkpoints on the same 100 fresh scenes (2820000–2820099). The five-seed runner waits for the two seed 101 jobs, then runs one seed at a time with six arms in parallel. The final summary verifies initial state and fixture hashes across all seeds and methods and reports the mean and sample standard deviation across seeds. [Single-seed runner](../scripts/run_dynamimic_square.sh) · [Five-seed runner](../scripts/run_dynamimic_square_seeds.sh)

The achieved-pose and command-target arms use the same absolute OSC execution interface and the same training, validation, and test schedules. Their label comparison measures the difference between the pose reached by the end effector and the pose requested from the controller.

## Other designs supported by the literature

- **Separate free-space transit from contact skills.** SkillMimicGen reaches 99.3% on Square D1 with its generated demonstrations and task-and-motion planning. A graph policy can retain responsibility for grasping and insertion, and use a simple collision-aware planner for known free-space waypoints. Compare against the same learned policy without that guidance on identical resets. [SkillMimicGen](https://arxiv.org/html/2410.18907#A20)
- **Learn a contact recovery policy on top of a stable BC policy.** Train a small graph residual for translation and wrist rotation from states where the model drifts or arrives misaligned. Collect corrective trajectories on training resets, keep the base BC frozen in the initial comparison, and measure both recovered successes and regressions. ResiP and CR-DAgger support testing recovery with targeted adaptation data rather than increasing the size of the original imitation model. [ResiP](https://residual-assembly.github.io/) · [CR-DAgger](https://compliant-residual-dagger.github.io/)
