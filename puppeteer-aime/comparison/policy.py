"""Generated from OpenBMB/ChatDev puppeteer b24e6e6 by extract_policy.py."""

import numpy as np
import torch
import torch.nn as nn


class MLP_PolicyNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, 512)
        self.fc2 = torch.nn.Linear(512, 128)
        self.fc3 = torch.nn.Linear(128, 32)
        self.fc4 = torch.nn.Linear(32, output_dim)
        self.relu = torch.nn.ReLU()
        self.softmax = torch.nn.Softmax(dim=1)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        x = x.to(torch.float32)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.relu(x)
        x = self.fc4(x)
        x = self.softmax(x)
        return x


class ContinuousREINFORCE:
    def logarithmic_cost(self, step):
        """Calculate logarithmic cost using config parameters"""
        scale = self.config["cost"]["scale"]
        growth_rate = self.config["cost"]["growth_rate"]
        normalized_step = (step + 1) / (self.max_step_num + 1)
        if self.config["cost"]["inverse"]:
            step_cost = scale * (
                1
                - torch.log(
                    torch.tensor(1 + growth_rate * normalized_step, device=self.device)
                )
                / torch.log(torch.tensor(1 + growth_rate, device=self.device))
            )
        else:
            step_cost = scale * (
                torch.log(
                    torch.tensor(1 + growth_rate * normalized_step, device=self.device)
                )
                / torch.log(torch.tensor(1 + growth_rate, device=self.device))
            )
        return step_cost

    def update_executed_trajectories(self):
        if self.current_task != self.previous_task:
            self.previous_task = self.current_task
            self.execution_count += 1
            num_to_add = self.execution_count - len(self.executed_trajectories)
            if num_to_add > 0:
                self.executed_trajectories.extend([[] for _ in range(num_to_add)])
        self.current_trajectories = self.executed_trajectories[self.execution_count - 1]

    def init_forward(self, global_info):
        self.current_task = global_info.task
        self.update_executed_trajectories()
        (state, rew) = self.get_state_representation(global_info)
        action_probs = self.policy_network(state)
        self.action_probs_history.append(action_probs.T.squeeze(1))
        self.reward_from_rm.append(rew)
        entropy = -(action_probs * torch.log(action_probs + 1e-10)).sum()
        self.entropy_history.append(entropy)
        m = torch.distributions.Categorical(action_probs)
        agent_indices = self.select_agents_by_threshold(action_probs).T.squeeze(1)
        self.current_trajectory_idx = 0
        length = len(self.current_trajectories) + agent_indices.shape[0]
        while len(self.current_trajectories) < length:
            self.current_trajectories.append([])
        for i, agent_idx in enumerate(agent_indices):
            prob_value = action_probs[0, agent_idx.item()]
            if i == 0:
                self.append_to_trajectory(
                    self.current_trajectory_idx,
                    agent_idx,
                    prob_value,
                    global_info,
                    None,
                    m,
                    rew,
                )
            else:
                trajectory_idx = len(self.current_trajectories) - len(agent_indices) + i
                self.append_to_trajectory(
                    trajectory_idx, agent_idx, prob_value, global_info, None, m, rew
                )
        return agent_indices

    def iter_forward(self, global_info):
        self.current_task = global_info.task
        if self.llm_prior:
            prior_action_probs = self.llm_policy.forward_prior(global_info)
        else:
            prior_action_probs = None
        (state, rew) = self.get_state_representation(global_info)
        action_probs = self.policy_network(state)
        if self.llm_prior_redistribution:
            action_probs = (
                1 - self.redistribution_weight
            ) * action_probs + self.redistribution_weight * prior_action_probs
            action_probs /= action_probs.sum()
        self.action_probs_history.append(action_probs.T.squeeze(1))
        self.reward_from_rm.append(rew)
        entropy = -(action_probs * torch.log(action_probs + 1e-10)).sum()
        self.entropy_history.append(entropy)
        m = torch.distributions.Categorical(action_probs)
        agent_indices = self.select_agents_by_threshold(action_probs).T.squeeze(1)
        self.current_trajectory_idx = global_info.path_id
        length = len(self.current_trajectories) + len(agent_indices) - 1
        original_length = len(self.current_trajectories)
        while len(self.current_trajectories) < length:
            self.current_trajectories.append([])
        for i, agent_idx in enumerate(agent_indices):
            prob_value = action_probs[0, agent_idx.item()]
            if i == 0:
                self.append_to_trajectory(
                    self.current_trajectory_idx,
                    agent_idx,
                    prob_value,
                    global_info,
                    prior_action_probs,
                    m,
                    rew,
                )
            else:
                trajectory_idx = original_length + i - 1
                self.current_trajectories[trajectory_idx] = self.clone_trajectory(
                    self.current_trajectory_idx
                )
                self.append_to_trajectory(
                    trajectory_idx,
                    agent_idx,
                    prob_value,
                    global_info,
                    prior_action_probs,
                    m,
                    rew,
                )
        return agent_indices

    def append_to_trajectory(
        self,
        trajectory_idx,
        agent_idx,
        prob_value,
        global_info,
        prior_action_probs,
        m,
        rew=0,
    ):
        cost = (
            self.logarithmic_cost(len(self.current_trajectories[trajectory_idx]))
            * self.agent_reward_factor[agent_idx.item()]
        )
        self.current_trajectories[trajectory_idx].append(
            {
                "prob": prob_value,
                "log_prob": m.log_prob(agent_idx),
                "state_identifier": global_info.workflow.state,
                "action": self.agent_role_list[agent_idx.item()],
                "reward": cost,
                "reward_model": rew,
                "prior_prob": prior_action_probs[agent_idx.item()]
                if prior_action_probs is not None
                else None,
            }
        )

    def clone_trajectory(self, source_idx):
        return [
            {
                "prob": t["prob"].clone(),
                "log_prob": t["log_prob"].clone(),
                "state_identifier": t["state_identifier"],
                "action": t["action"],
                "reward": t["reward"],
                "reward_model": t["reward_model"],
                "prior_prob": t["prior_prob"].clone()
                if t["prior_prob"] is not None
                else None,
            }
            for t in self.current_trajectories[source_idx][:-1]
        ]

    def calculate_returns(self, trajectory):
        returns = []
        R = 0
        for t in reversed(trajectory):
            R = t.get("reward", 0) + self.gamma * R
            returns.insert(0, R)
        return torch.tensor(returns, device=self.device)

    def update(self):
        if not self.training:
            metrics = {
                "reasoning/action_probs": torch.sum(
                    torch.stack(self.action_probs_history), dim=0
                ),
                "training/entropy": np.mean(
                    [e.detach().cpu().item() for e in self.entropy_history]
                ),
            }
            self.current_trajectories = []
            self.executed_trajectories = []
            self.entropy_history = []
            self.execution_count = 0
            return {}
        if len(self.executed_trajectories) >= self.sample_size:
            episode_returns = []
            episode_lengths = []
            episode_last_rewards = []
            episode_acc = []
            episode_tokens = []
            episode_cost = []
            episode_metrics = {}
            kl_losses = []
            policy_loss = []
            episode_loss = []
            for trajectories in self.executed_trajectories[: self.sample_size]:
                task_avg_length = []
                task_avg_reward = []
                task_last_reward = []
                task_acc = []
                task_avg_tokens = []
                task_avg_cost = []
                task_avg_metrics = []
                for trajectory in trajectories:
                    if trajectory[-1].get("finalized", False):
                        returns = self.calculate_returns(trajectory)
                        task_avg_reward.append(sum(returns))
                        task_avg_length.append(len(trajectory))
                        task_last_reward.append(trajectory[-1].get("reward", 0))
                        task_avg_tokens.append(trajectory[-1].get("total_tokens", 0))
                        task_avg_cost.append(trajectory[-1].get("total_cost", 0))
                        task_avg_metrics.append(trajectory[-1].get("metrics", {}))
                        if task_last_reward[-1] > 0:
                            task_acc.append(1)
                        else:
                            task_acc.append(0)
                        for t, R in zip(trajectory, returns):
                            if (
                                t.get("prob", None) is not None
                                and t.get("prior_prob", None) is not None
                            ):
                                kl_loss = t.get("prior_prob", 0) * torch.log(
                                    t["prior_prob"] / (t["prob"] + 1e-10)
                                )
                            else:
                                kl_loss = 0
                            kl_loss = torch.tensor(kl_loss).to(self.device)
                            kl_losses.append(kl_loss)
                            loss = (
                                -t["log_prob"] * R + self.lambda_kl_loss * kl_loss
                            ).to(self.device)
                            if loss.dim() == 0:
                                loss = loss.view(1)
                            elif loss.dim() == 1:
                                pass
                            policy_loss.append(loss)
                if len(task_avg_length) == 0:
                    continue
                else:
                    episode_lengths.append(sum(task_avg_length) / len(task_avg_length))
                if len(task_avg_reward) == 0:
                    continue
                else:
                    episode_returns.append(sum(task_avg_reward) / len(task_avg_reward))
                if len(task_last_reward) == 0:
                    continue
                else:
                    episode_last_rewards.append(
                        sum(task_last_reward) / len(task_last_reward)
                    )
                if len(task_avg_tokens) == 0:
                    continue
                else:
                    episode_tokens.append(sum(task_avg_tokens) / len(task_avg_tokens))
                if len(task_avg_cost) == 0:
                    continue
                else:
                    episode_cost.append(sum(task_avg_cost) / len(task_avg_cost))
                if len(task_acc) == 0:
                    continue
                else:
                    episode_acc.append(sum(task_acc) / len(task_acc))
                if len(task_avg_metrics) == 0:
                    continue
                elif task_avg_metrics[0] == {}:
                    continue
                else:
                    for key in task_avg_metrics[0].keys():
                        if key not in episode_metrics:
                            episode_metrics[key] = []
                        episode_metrics[key].append(
                            sum([m[key] for m in task_avg_metrics])
                            / len(task_avg_metrics)
                        )
            if policy_loss:
                policy_loss = torch.stack(policy_loss).sum() / self.sample_size
                policy_loss -= sum(self.entropy_history)
                self.optimizer.zero_grad()
                policy_loss.backward()
                self.optimizer.step()
                metrics = {
                    "reasoning/action_probs": torch.sum(
                        torch.stack(self.action_probs_history), dim=0
                    ),
                    "reasoning/reward_from_rm": sum(self.reward_from_rm),
                    "reasoning/acc": np.mean([a for a in episode_acc]),
                    "reasoning/tokens": np.mean([t for t in episode_tokens]),
                    "reasoning/cost": np.mean([c for c in episode_cost]),
                    "training/policy_loss": policy_loss.item(),
                    "reasoning/mean_return": np.mean(
                        [r.detach().cpu().item() for r in episode_returns]
                    ),
                    "reasoning/mean_episode_length": np.mean(episode_lengths),
                    "reasoning/mean_last_reward": np.mean(
                        [r.detach().cpu().item() for r in episode_last_rewards]
                    ),
                    "training/mean_kl_loss": np.mean(
                        [kl.detach().cpu().item() for kl in kl_losses]
                    ),
                    "training/entropy": np.mean(
                        [e.detach().cpu().item() for e in self.entropy_history]
                    ),
                }
                metrics.update(
                    {
                        f"reasoning/{key}": np.mean(
                            [r.cpu().item() for r in episode_metrics[key]]
                        )
                        for key in episode_metrics
                    }
                )
                self.global_step += 1
                self.policy_losses.append(policy_loss.item())
                self.current_trajectories = []
                self.executed_trajectories = []
                self.entropy_history = []
                self.execution_count = 0
                self.reward_from_rm = []
                self.action_probs_history = []
                self.llm_action_probs_history = []
                return {
                    "policy_loss": policy_loss.item(),
                    "mean_reward": returns.mean().item(),
                }
        return {}

    def finalize_task(self, transition, global_info):
        self.current_trajectories = self.executed_trajectories[self.execution_count - 1]
        idx = transition.get("path_id", 0)
        if self.current_trajectories and idx < len(self.current_trajectories):
            (state, rew) = self.get_state_representation(global_info)
            action_probs = self.policy_network(state)
            prob_value = action_probs[0, self.end_action.item()]
            m = torch.distributions.Categorical(action_probs)
            current_trajectory = self.current_trajectories[idx]
            for index, action in enumerate(global_info.workflow.workflow):
                cost = action.cost
                current_trajectory[index]["reward"] *= cost / 100000
            if current_trajectory:
                step_reward = self.logarithmic_cost(len(current_trajectory))
                total_tokens = global_info.total_tokens
                total_cost = global_info.total_cost
                if transition.get("reward", 0) > 0:
                    reward = (
                        transition.get("reward", 0)
                        + self.agent_reward_factor[self.end_action.item()] * step_reward
                    )
                else:
                    reward = (
                        transition.get("reward", 0)
                        - self.agent_reward_factor[self.end_action.item()] * step_reward
                    )
                if (
                    current_trajectory[-1].get("action")
                    == self.agent_role_list[self.end_action.item()]
                ):
                    current_trajectory[-1]["reward"] = reward
                    current_trajectory[-1]["total_tokens"] = total_tokens
                    current_trajectory[-1]["total_cost"] = total_cost
                    current_trajectory[-1]["finalized"] = True
                    current_trajectory[-1]["reward_model"] = rew
                    current_trajectory[-1]["metrics"] = transition.get("metrics", {})
                else:
                    current_trajectory.append(
                        {
                            "prob": prob_value,
                            "log_prob": m.log_prob(self.end_action),
                            "state_identifier": transition.get(
                                "state", global_info.workflow.state
                            ),
                            "action": self.agent_role_list[self.end_action.item()],
                            "reward": reward,
                            "reward_model": rew,
                            "finalized": True,
                            "total_tokens": total_tokens,
                            "total_cost": total_cost,
                            "metrics": transition.get("metrics", {}),
                        }
                    )
        self.rewards_history.append(transition.get("reward", 0))

    def select_agents_by_threshold(self, action_probs, threshold=0.1):
        threshold = 2 / self.agent_graph.num
        selected_indices = torch.nonzero(action_probs[0] > threshold).squeeze(1)
        if len(selected_indices) == 0:
            num_to_select = min(self.max_path, self.max_num_agents)
            selected_indices = torch.multinomial(
                action_probs, num_to_select, replacement=False
            )
            return selected_indices
        else:
            probs = action_probs[0][selected_indices]
            sorted_idx = torch.argsort(probs, descending=True)
            selected_indices = selected_indices[sorted_idx]
            num_agents_to_select = min(
                len(selected_indices), self.max_path, self.max_num_agents
            )
            selected_indices = selected_indices[:num_agents_to_select]
        return selected_indices.unsqueeze(0)
