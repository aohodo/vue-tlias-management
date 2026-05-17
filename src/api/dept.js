import request from "@/utils/request";

// 查询部门列表
export const queryAllApi = () => request.get('/depts')

// 新增部门
export const saveApi = (data) => request.post('/depts', data)

// 根据id查询部门
export const queryByIdApi = (id) => request.get(`/depts/${id}`)

// 修改部门
export const updateApi = (data) => request.put('/depts', data)

// 删除部门
export const deleteApi = (id) => request.delete(`/depts?id=${id}`)